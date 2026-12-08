"""监测引擎：漏帧零向量判分、实测值补交、限步补算与原子提交（含并发修复）。

核心规则：
- 帧按连续编号分批到达；漏帧以零向量即时判分，告警立即可见。
- 实测值一次只补交一帧，先记入待生效区（pending），不立即改分。
- 补算按"每步最多 K 帧"推进；补算暂停期间送帧/补交仍可完成，
  新帧始终按已发布序列的尾隐状态判分，并自动纳入追齐范围。
- 补算游标追齐全部已接收帧时才一次性发布新分数与告警；
  发布前若发现影子结果用过的帧输入已过时（漏帧在取用后才补交），
  过时结果一律不发布，作废受影响的补算并留待下一步重算。
- 每一步实际补算的帧数都入账（含事后作废的步），作废帧计入原步上限，
  页面可逐步查看；最终分数与告警和更正序列从头推理逐位一致。
- 可注入一步失败：失败时保留旧结果，可安全重试。

并发模型：所有读写状态的方法都在同一把可重入锁内执行，保证两个页面
同时"推进一步 / 送帧 / 补交"时引擎内部不发生交错。
"""
from __future__ import annotations

import threading

import numpy as np

from .rnn import FixedRNN

FLOAT_BYTES = 8  # float64


class Engine:
    def __init__(self, rnn: FixedRNN | None = None, threshold: float = 0.75, max_step: int = 4):
        self.rnn = rnn or FixedRNN()
        self.threshold = float(threshold)
        self.max_step = max(1, int(max_step))
        self._lock = threading.RLock()
        self.reset()

    # ------------------------------------------------------------------ 状态
    def reset(self):
        with self._lock:
            self.values: list[np.ndarray] = []   # 已发布序列实际用于判分的帧值（漏帧为零向量）
            self.missing: list[bool] = []        # 每帧是否仍是漏帧
            self.states: list[np.ndarray] = []   # 历史隐状态缓存（已发布）
            self.scores: list[float] = []
            self.alert_flags: list[bool] = []
            self.pending: dict[int, np.ndarray] = {}  # 已补交、待生效的实测值
            self.session: dict | None = None     # 进行中的补算会话
            self.fail_next = False               # 注入：下一步失败
            self.commits: list[dict] = []        # 历次提交记录
            self.step_log: list[dict] = []       # 全部步进记录（含已作废步）
            self._step_seq = 0                   # 全局步进序号
            self.campaign_voided = 0             # 本轮补算累计作废帧数
            self.campaign_steps: list[dict] = []  # 本轮补算涉及的全部步进记录

    def configure(self, threshold: float | None = None, max_step: int | None = None) -> None:
        """更新门限/步限。门限变化按演练口径同步重标已发布告警标志。"""
        with self._lock:
            if threshold is not None:
                self.threshold = float(threshold)
                self.alert_flags = [s > self.threshold for s in self.scores]
            if max_step is not None:
                self.max_step = max(1, int(max_step))

    def request_failure(self) -> None:
        """注入：下一次推进一步失败（保留旧结果，可重试）。"""
        with self._lock:
            self.fail_next = True

    # ------------------------------------------------------------------ 接收
    def ingest_batch(self, frames: list[dict]) -> list[dict]:
        """送入一批连续编号的帧。漏帧 dropped=True，以零向量判分。

        补算暂停期间也可调用：新帧始终按已发布序列的尾隐状态判分
        （不读取补算影子缓存），并自动纳入本次补算的追齐范围。
        整个送批在锁内原子完成，与"推进一步"并发也不会互相穿插。
        """
        with self._lock:
            out = []
            for fr in frames:
                idx = len(self.values)
                dropped = bool(fr.get("dropped"))
                if dropped:
                    x = np.zeros(self.rnn.in_dim, dtype=np.float64)
                else:
                    x = np.asarray(fr["values"], dtype=np.float64)
                    if x.shape != (self.rnn.in_dim,):
                        raise ValueError(f"帧 {idx} 维度应为 {self.rnn.in_dim}")
                # 补算进行中 self.states 仍是已发布缓存，新帧天然沿用旧序列判分
                h_prev = self.states[-1] if self.states else self.rnn.zero_state()
                h, s = self.rnn.step(h_prev, x)
                self.values.append(x)
                self.missing.append(dropped)
                self.states.append(h)
                self.scores.append(float(s))
                self.alert_flags.append(bool(s > self.threshold))
                out.append(
                    {
                        "index": idx,
                        "dropped": dropped,
                        "score": float(s),
                        "alert": bool(s > self.threshold),
                    }
                )
            return out

    # ------------------------------------------------------------------ 补交
    def backfill(self, index: int, values) -> dict:
        """补交一帧实测值（一次只补一帧）。只登记，不改分。

        若该帧已被进行中的补算会话取用（影子结果基于零向量算出），
        则整条受影响影子链作废、游标回退到最早待生效帧，受影响补算
        留待下一步；已收帧与已登记实测值全部保留，过时结果不会发布。
        """
        with self._lock:
            index = int(index)
            if not 0 <= index < len(self.values):
                raise ValueError(f"帧序号 {index} 越界（已接收 {len(self.values)} 帧）")
            if not self.missing[index]:
                raise ValueError(f"帧 {index} 不是漏帧，无需补交")
            if index in self.pending:
                raise ValueError(f"帧 {index} 已有待生效的实测值")
            x = np.asarray(values, dtype=np.float64)
            if x.shape != (self.rnn.in_dim,):
                raise ValueError(f"实测值维度应为 {self.rnn.in_dim}")
            self.pending[index] = x
            rolled_back = False
            sess = self.session
            if sess is not None and index < sess["cursor"]:
                # 补交帧已被影子链取用：作废过时结果，回退重算（不发布任何东西）
                self._rollback(f"帧 {index} 在游标 {sess['cursor']} 前补交，作废已取用的过时影子结果")
                rolled_back = True
            return {
                "index": index,
                "pending": sorted(self.pending),
                "rolled_back": rolled_back,
                "cursor": self.session["cursor"] if self.session else None,
            }

    # ------------------------------------------------------------------ 补算
    def _open_session(self):
        """从最早待生效帧开启（或重开）补算会话。"""
        # 仅在一轮补算的首次开启时清零本轮作废/步进账目；回退重开时保留
        if self.session is None:
            self.campaign_voided = 0
            self.campaign_steps = []
        start = min(self.pending)
        h_prev = self.states[start - 1] if start > 0 else self.rnn.zero_state()
        self.session = {
            "start": start,
            "cursor": start,
            "h": h_prev.copy(),
            "states": {},        # 影子隐状态缓存：帧号 -> h_t
            "scores": {},        # 影子分数：帧号 -> score_t
            "used_pending": {},  # 帧号 -> 该帧影子计算是否取用了 pending 实测值
            "recomputed": 0,     # 当前会话内有效影子帧数
            "target_seen": len(self.values),  # 历次步进观察到的最大已接收帧数
            "active_steps": [],  # 当前会话尚未终结的步进记录（对象同时挂在 step_log）
        }

    def _rollback(self, reason: str) -> int:
        """作废当前会话的全部影子结果并回退到最早待生效帧。

        已执行步进的记录保留在 step_log 中（状态标为 voided），
        其帧数计入原步上限、不退还预算；返回本次作废的帧数。
        """
        sess = self.session
        voided = 0
        for entry in sess["active_steps"]:
            entry["status"] = "voided"
            entry["note"] = reason
            voided += entry["count"]
        self.campaign_voided += voided
        self._open_session()  # pending 与已收帧均保留，仅影子链推倒重来
        return voided

    def step(self) -> dict:
        """推进一步补算，本步最多补算 max_step 帧。

        追齐全部已接收帧且影子结果未过时才原子发布；若本步追齐旧
        目标前有新帧到达（或发布前发现输入过时），则不发布，留待
        下一步继续，本步实际补算帧数照常入账。
        """
        with self._lock:
            if self.fail_next:
                self.fail_next = False
                return {"ok": False, "error": "模拟注入的一步失败：旧结果已保留，可重试"}
            if self.session is None:
                if not self.pending:
                    return {"ok": True, "done": True, "committed": False,
                            "recomputed": 0, "message": "没有待补算的帧"}
                self._open_session()
            sess = self.session
            n = min(self.max_step, len(self.values) - sess["cursor"])
            frames = list(range(sess["cursor"], sess["cursor"] + n))
            for i in frames:
                use_pending = i in self.pending
                x = self.pending[i] if use_pending else self.values[i]
                h, s = self.rnn.step(sess["h"], x)
                sess["h"] = h
                sess["states"][i] = h
                sess["scores"][i] = float(s)
                sess["used_pending"][i] = use_pending
                sess["recomputed"] += 1
            sess["cursor"] += n

            self._step_seq += 1
            entry = {
                "seq": self._step_seq,
                "frames": frames,
                "count": n,
                "status": "active",
                "note": "",
            }
            self.step_log.append(entry)
            sess["active_steps"].append(entry)
            self.campaign_steps.append(entry)

            result = {
                "ok": True,
                "done": False,
                "committed": False,
                "deferred": False,
                "recomputed": n,
                "voided": 0,
                "cursor": sess["cursor"],
                "target": len(self.values),
            }

            # 追齐判定在锁内重新读取已接收帧数。
            # target_seen = 历次步进已观察到的最大目标：本步算到这个位置仍未追齐，
            # 说明帧是在补算暂停期间（步进之间）到达的，标记“发布延后”。
            if sess["cursor"] < len(self.values):
                if sess["cursor"] >= sess["target_seen"]:
                    entry["note"] = "追齐临界有新帧到达，发布延后，留待下一步"
                    result["deferred"] = True
                    result["message"] = "本步补算已入账；追齐临界收到新帧，发布延后"
                sess["target_seen"] = len(self.values)
                result["target"] = len(self.values)
                return result
            sess["target_seen"] = len(self.values)

            # 发布前防御性过时检查：影子帧取用的输入必须与当前 pending 状态一致
            stale = [
                i for i in sess["states"]
                if sess["used_pending"].get(i, False) != (i in self.pending)
            ]
            if stale:
                voided = self._rollback(
                    f"帧 {stale} 的影子结果已过时（发布前收到实测值），过时结果不发布"
                )
                entry = self.step_log[-1]  # _rollback 已把本步标记为 voided
                result["deferred"] = True
                result["voided"] = voided
                result["cursor"] = self.session["cursor"]
                result["target"] = len(self.values)
                result["message"] = f"作废 {voided} 帧过时结果，已回退，留待下一步重算"
                return result

            result["commit"] = self._commit()
            result["done"] = True
            result["committed"] = True
            return result

    def _commit(self) -> dict:
        """追齐后原子提交：整体替换 [start, end) 的状态/分数/告警。"""
        sess = self.session
        start, end = sess["start"], len(self.values)
        added, retracted = [], []
        for i in range(start, end):
            new_alert = sess["scores"][i] > self.threshold
            old_alert = self.alert_flags[i]
            if new_alert and not old_alert:
                added.append(i)
            elif old_alert and not new_alert:
                retracted.append(i)
        for i in range(start, end):
            self.values[i] = self.pending.get(i, self.values[i])
            self.states[i] = sess["states"][i]
            self.scores[i] = sess["scores"][i]
            self.alert_flags[i] = sess["scores"][i] > self.threshold
        for i in self.pending:
            self.missing[i] = False
        for entry in sess["active_steps"]:
            entry["status"] = "committed"
            entry["note"] = "随追齐提交发布"
        summary = {
            "start": start,
            "end": end,
            "recomputed": sess["recomputed"],       # 发布时有效影子帧数
            "voided_frames": self.campaign_voided,  # 本轮作废过的帧数（计入各步上限）
            "steps": [
                {"seq": e["seq"], "count": e["count"], "status": e["status"]}
                for e in self.campaign_steps
            ],
            "added": added,
            "retracted": retracted,
            "corrected": sorted(self.pending),
        }
        self.commits.append(summary)
        self.pending.clear()
        self.session = None
        return summary

    # ------------------------------------------------------------------ 校验
    def verify(self, atol: float = 1e-10) -> dict:
        """用更正后的已发布序列从头推理，与当前状态逐帧比对。"""
        with self._lock:
            states, scores = self.rnn.run(self.values)
            max_state_diff = 0.0
            max_score_diff = 0.0
            alerts_match = True
            for i in range(len(self.values)):
                if states:
                    max_state_diff = max(
                        max_state_diff, float(np.max(np.abs(states[i] - self.states[i])))
                    )
                max_score_diff = max(max_score_diff, abs(scores[i] - self.scores[i]))
                if (scores[i] > self.threshold) != self.alert_flags[i]:
                    alerts_match = False
            match = max_state_diff <= atol and max_score_diff <= atol and alerts_match
            return {
                "match": bool(match),
                "max_state_diff": max_state_diff,
                "max_score_diff": max_score_diff,
                "alerts_match": alerts_match,
            }

    # ------------------------------------------------------------------ 视图
    def cache_bytes(self) -> int:
        """历史隐状态缓存字节数（已发布部分）。"""
        with self._lock:
            return len(self.states) * self.rnn.hidden * FLOAT_BYTES

    def shadow_bytes(self) -> int:
        """补算会话的影子隐状态缓存字节数。"""
        with self._lock:
            if not self.session:
                return 0
            return len(self.session["states"]) * self.rnn.hidden * FLOAT_BYTES

    def status(self) -> dict:
        with self._lock:
            sess = self.session
            return {
                "threshold": self.threshold,
                "max_step": self.max_step,
                "fail_next": self.fail_next,
                "frame_count": len(self.values),
                "missing": [i for i, m in enumerate(self.missing) if m],
                "pending": sorted(self.pending),
                "alerts": [i for i, a in enumerate(self.alert_flags) if a],
                "session": None
                if sess is None
                else {
                    "start": sess["start"],
                    "cursor": sess["cursor"],
                    "target": len(self.values),
                    "recomputed": sess["recomputed"],
                    "campaign_voided": self.campaign_voided,
                },
                "step_log": [dict(e) for e in self.step_log],
                "voided_total": self.campaign_voided,
                "cache_bytes": self.cache_bytes(),
                "shadow_bytes": self.shadow_bytes(),
                "hidden": self.rnn.hidden,
                "in_dim": self.rnn.in_dim,
                "commits": self.commits,
                "frames": [
                    {
                        "index": i,
                        "missing": self.missing[i],
                        "pending": i in self.pending,
                        "score": self.scores[i],
                        "alert": self.alert_flags[i],
                    }
                    for i in range(len(self.values))
                ],
            }
