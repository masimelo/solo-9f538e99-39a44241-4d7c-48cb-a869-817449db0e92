"""引擎与接口自测：漏帧零向量判分、逐帧补交、限步补算、失败重试、从头一致性。

并含两处竞态的回归测试：
1. 最后一步追齐瞬间另一页送入新帧：不得报错，发布延后到下一步追齐；
2. 影子已取用的漏帧在发布前补交：过时结果不得发布，回退重算且作废计账。
"""
import threading

import numpy as np
import pytest

from app.engine import Engine
from app.rnn import FixedRNN
from app.scenario import DROPS, TOTAL_FRAMES, Scenario, true_value


def make_engine(max_step=4):
    return Engine(rnn=FixedRNN(), threshold=0.75, max_step=max_step)


def feed_all(engine):
    sc = Scenario()
    while True:
        batch = sc.next_batch()
        if not batch:
            break
        engine.ingest_batch(batch)


def drain(engine, max_steps=1000):
    """逐步推进直到补算完成；返回各步结果。"""
    results = []
    for _ in range(max_steps):
        r = engine.step()
        results.append(r)
        assert r["ok"]
        if r["done"]:
            break
    return results


def corrected_values():
    """全部补交生效后的更正序列（用于独立从头推理）。"""
    return [true_value(i) for i in range(TOTAL_FRAMES)]


# ------------------------------------------------------------ 引擎核心
def test_dropped_frames_scored_with_zero_vector():
    eng = make_engine()
    feed_all(eng)
    assert eng.status()["frame_count"] == TOTAL_FRAMES
    assert eng.status()["missing"] == sorted(DROPS)
    for i in DROPS:
        assert np.allclose(eng.values[i], 0.0)  # 漏帧以零向量判分
    assert len(eng.states) == TOTAL_FRAMES  # 隐状态缓存覆盖全部帧


def test_backfill_one_frame_only_and_validation():
    eng = make_engine()
    feed_all(eng)
    idx = sorted(DROPS)[0]
    out = eng.backfill(idx, true_value(idx))
    assert out["pending"] == [idx]
    with pytest.raises(ValueError):
        eng.backfill(idx, true_value(idx))          # 重复补交
    with pytest.raises(ValueError):
        eng.backfill(0, true_value(0))              # 非漏帧
    with pytest.raises(ValueError):
        eng.backfill(TOTAL_FRAMES + 5, [0, 0, 0, 0])  # 越界
    with pytest.raises(ValueError):
        eng.backfill(sorted(DROPS)[1], [1.0, 2.0])  # 维度错误


def test_step_budget_respected():
    eng = make_engine(max_step=3)
    feed_all(eng)
    for i in sorted(DROPS):
        eng.backfill(i, true_value(i))
    r = eng.step()
    assert r["ok"] and not r["done"]
    assert r["recomputed"] == 3  # 每步最多补算 3 帧


def test_commit_matches_from_scratch_and_alert_diff():
    eng = make_engine(max_step=4)
    feed_all(eng)
    zero_alerts = set(eng.status()["alerts"])
    for i in sorted(DROPS):
        eng.backfill(i, true_value(i))
    results = drain(eng)
    commit = results[-1]["commit"]

    # 与更正后序列从头推理一致
    v = eng.verify()
    assert v["match"], v
    states, scores = eng.rnn.run(corrected_values())
    for i in range(TOTAL_FRAMES):
        assert np.allclose(states[i], eng.states[i], atol=1e-12)
        assert scores[i] == pytest.approx(eng.scores[i], abs=1e-12)

    # 新增/撤回告警清单与独立比对一致
    true_alerts = {i for i, s in enumerate(scores) if s > eng.threshold}
    assert set(commit["added"]) == true_alerts - zero_alerts
    assert set(commit["retracted"]) == zero_alerts - true_alerts
    assert commit["added"] and commit["retracted"]  # 样例应同时产生新增与撤回
    assert commit["recomputed"] == TOTAL_FRAMES - min(DROPS)  # 实际补算帧数


def test_ingest_during_recompute_extends_target():
    eng = make_engine(max_step=4)
    sc = Scenario()
    eng.ingest_batch(sc.next_batch())   # 0..7，无漏帧
    eng.ingest_batch(sc.next_batch())   # 8..15
    eng.ingest_batch(sc.next_batch())   # 16..23，含漏帧 19、20
    eng.backfill(19, true_value(19))
    eng.backfill(20, true_value(20))
    r1 = eng.step()
    assert r1["target"] == 24
    # 补算期间继续接收新帧，仍按旧序列判分
    eng.ingest_batch(sc.next_batch())   # 24..31
    eng.ingest_batch(sc.next_batch())   # 32..39，含漏帧 35
    eng.backfill(35, true_value(35))
    drain(eng)
    assert eng.status()["frame_count"] == 40
    v = eng.verify()
    assert v["match"], v
    # 提交后漏帧标记全部清除
    assert eng.status()["missing"] == []


def test_late_backfill_before_cursor_restarts_session():
    eng = make_engine(max_step=2)
    feed_all(eng)
    eng.backfill(43, true_value(43))
    r = eng.step()  # 游标越过 42
    assert eng.session["cursor"] > 42
    # 本步实际补算 2 帧且入账
    assert r["recomputed"] == 2 and eng.status()["step_log"][-1]["count"] == 2
    out = eng.backfill(42, true_value(42))  # 补交帧落在游标之前 → 会话回退
    assert out["rolled_back"] is True
    assert eng.session["cursor"] == 42
    # 作废的步进仍在账目里，状态标 voided，帧数计入原上限（不退还）
    log = eng.status()["step_log"]
    assert log[0]["status"] == "voided" and log[0]["count"] == 2
    assert eng.status()["voided_total"] == 2
    drain(eng)
    assert eng.verify()["match"]
    commit = eng.commits[-1]
    assert commit["voided_frames"] == 2
    # 步进账目不丢：有效帧数 + 作废帧数 = 各步 count 之和
    assert sum(s["count"] for s in commit["steps"]) == commit["recomputed"] + 2


def test_simulated_failure_keeps_old_results_and_retry():
    eng = make_engine(max_step=4)
    feed_all(eng)
    for i in sorted(DROPS):
        eng.backfill(i, true_value(i))
    scores_before = list(eng.scores)
    states_before = [h.copy() for h in eng.states]

    eng.fail_next = True
    r = eng.step()
    assert r["ok"] is False
    assert eng.scores == scores_before  # 旧结果保留
    assert all(np.array_equal(a, b) for a, b in zip(states_before, eng.states))
    assert eng.session is None          # 失败未开启补算
    assert eng.fail_next is False       # 注入已消耗，可重试

    drain(eng)                          # 重试成功
    assert eng.verify()["match"]


def test_cache_bytes():
    eng = make_engine()
    feed_all(eng)
    assert eng.cache_bytes() == TOTAL_FRAMES * eng.rnn.hidden * 8
    eng.backfill(19, true_value(19))
    eng.step()
    assert eng.shadow_bytes() > 0
    drain(eng)
    assert eng.shadow_bytes() == 0


# ------------------------------------------------------------ Flask 接口
@pytest.fixture()
def client():
    from app.server import app
    import app.server as srv

    srv.engine.reset()
    srv.scenario = None
    app.config.update(TESTING=True)
    with app.test_client() as c:
        yield c


def test_flask_full_drill(client):
    assert client.post("/api/load_sample", json={}).get_json()["ok"]
    # 送完全部样例帧
    for _ in range(TOTAL_FRAMES // 8):
        resp = client.post("/api/ingest_batch", json={})
        assert resp.get_json()["ok"]
    st = client.get("/api/status").get_json()
    assert st["frame_count"] == TOTAL_FRAMES
    assert st["missing"] == sorted(DROPS)

    # 逐帧补交（一次一帧），实测值取自样例真值接口
    for i in sorted(DROPS):
        truth = client.get(f"/api/truth/{i}").get_json()["values"]
        assert client.post("/api/backfill", json={"index": i, "values": truth}).get_json()["ok"]

    # 注入一步失败 → 保留旧结果 → 重试
    client.post("/api/config", json={"max_step": 5})
    client.post("/api/fail_next")
    bad = client.post("/api/step")
    assert bad.status_code == 500 and bad.get_json()["ok"] is False
    steps = 0
    while True:
        r = client.post("/api/step").get_json()
        assert r["ok"]
        steps += 1
        if r.get("done"):
            break
    assert steps > 1  # 步限生效，多步才追齐

    st = client.get("/api/status").get_json()
    assert st["commits"], "应有一次提交"
    commit = st["commits"][-1]
    assert commit["added"] and commit["retracted"]
    assert st["cache_bytes"] == TOTAL_FRAMES * st["hidden"] * 8

    v = client.get("/api/verify").get_json()
    assert v["match"]


def test_flask_backfill_rejects_non_missing(client):
    client.post("/api/load_sample", json={})
    client.post("/api/ingest_batch", json={})
    resp = client.post("/api/backfill", json={"index": 0, "values": [0, 0, 0, 0]})
    assert resp.status_code == 400


# ------------------------------------------------------------ 竞态回归
def test_ingest_at_catchup_boundary_defers_commit_instead_of_error():
    """竞态1（确定性）：最后一步追齐前新帧到达 → 延后发布，不报错，下一步追齐才提交。"""
    eng = make_engine(max_step=2)
    sc = Scenario()
    for _ in range(3):
        eng.ingest_batch(sc.next_batch())          # 0..23，漏帧 19、20
    eng.backfill(19, true_value(19))
    eng.backfill(20, true_value(20))
    eng.step()
    r = eng.step()                                  # cursor=23，再一步本应追齐 24
    assert r["cursor"] == 23 and not r["done"]

    # 另一页在临界步进前先送入新帧（锁保证两种顺序都安全；先送帧这种顺序旧码必崩）
    eng.ingest_batch(sc.next_batch())               # 24..31
    r = eng.step()
    assert r["ok"] and r["committed"] is False and r["deferred"] is True
    assert r["target"] == 32 and r["cursor"] == 25  # 本步补算仍计入上限
    assert eng.session is not None                  # 补算留待下一步，没有悬崩
    # 步进账目记录了延后原因
    assert "延后" in eng.status()["step_log"][-1]["note"]

    drain(eng)
    st = eng.status()
    assert eng.verify()["match"]
    assert st["frame_count"] == 32 and st["missing"] == [] and st["pending"] == []


def test_concurrent_step_and_ingest_never_raises():
    """竞态1（并发压测）：步进线程与送帧线程并发 300 轮，无异常、状态可校验。"""
    for _ in range(300):
        eng = make_engine(max_step=2)
        sc = Scenario()
        for _ in range(3):
            eng.ingest_batch(sc.next_batch())
        eng.backfill(19, true_value(19))
        eng.backfill(20, true_value(20))
        errors = []

        def worker_step():
            try:
                for _ in range(80):
                    r = eng.step()
                    if not r["ok"] or r["done"]:
                        return
            except Exception as ex:  # 旧实现这里会抛 KeyError
                errors.append(repr(ex))

        def worker_ingest():
            try:
                for _ in range(3):
                    eng.ingest_batch(sc.next_batch())
            except Exception as ex:
                errors.append(repr(ex))

        t1 = threading.Thread(target=worker_step)
        t2 = threading.Thread(target=worker_ingest)
        t1.start(); t2.start(); t1.join(); t2.join()
        drain(eng)
        assert not errors
        st = eng.status()
        assert st["frame_count"] == 48 and st["pending"] == []
        assert eng.verify()["match"]
        assert st["missing"] == [35, 42, 43]  # 只补交了 19、20


def test_backfill_after_frame_consumed_does_not_publish_stale_results():
    """竞态2（确定性）：影子已取用零向量的漏帧，发布前补交 → 过时结果作废、不发布。"""
    eng = make_engine(max_step=2)
    sc = Scenario()
    for _ in range(3):
        eng.ingest_batch(sc.next_batch())      # 0..23
    eng.backfill(19, true_value(19))           # 只补 19，帧 20 仍缺
    r = eng.step()                             # 19->21：帧 20 的零向量结果已入影子
    assert r["recomputed"] == 2
    out = eng.backfill(20, true_value(20))     # 发布前补交已取用帧
    assert out["rolled_back"] is True and out["cursor"] == 19
    assert eng.session is not None             # 未发布，受影响补算留待下一步
    # 已收帧与实测值都保留
    assert eng.status()["frame_count"] == 24
    assert set(eng.pending) == {19, 20}
    # 已发布视图仍是旧（零向量）分数与旧告警，错误告警没有被"洗"成已更正
    assert eng.missing[20] is True
    log = eng.status()["step_log"]
    assert log[0]["status"] == "voided" and log[0]["count"] == 2

    drain(eng)                                 # 下一步起重算追齐
    st = eng.status()
    assert st["missing"] == [] and st["pending"] == []
    assert eng.verify()["match"]               # 最终与更正序列从头推理一致
    # 提交摘要里帧 20 必须来自实测值（corrected 含 20）
    assert 20 in eng.commits[-1]["corrected"]


def test_concurrent_step_and_backfill_never_publishes_stale():
    """竞态2（并发压测）：步进与补交同时发生，补交绝不被丢、过时结果绝不发布。"""
    for _ in range(300):
        eng = make_engine(max_step=20)
        sc = Scenario()
        for _ in range(3):
            eng.ingest_batch(sc.next_batch())
        eng.backfill(19, true_value(19))
        errors = []

        def do_step():
            try:
                eng.step()
            except Exception as ex:
                errors.append(repr(ex))

        def do_backfill():
            try:
                eng.backfill(20, true_value(20))
            except Exception as ex:
                errors.append(repr(ex))

        t1 = threading.Thread(target=do_step)
        t2 = threading.Thread(target=do_backfill)
        t1.start(); t2.start(); t1.join(); t2.join()
        assert not errors
        drain(eng)
        st = eng.status()
        # 旧实现：补交可能被提交跳过，pending 残留且 missing 仍挂 True
        assert st["pending"] == [] and st["missing"] == []
        assert 20 in eng.commits[-1]["corrected"]
        assert eng.verify()["match"]


def test_ingest_while_paused_uses_published_sequence_and_counts_steps():
    """单步推理暂停：送帧/补交照常完成；新帧按已发布序列判分；每步实际补算帧数可查。"""
    eng = make_engine(max_step=2)
    sc = Scenario()
    for _ in range(3):
        eng.ingest_batch(sc.next_batch())      # 0..23
    eng.backfill(19, true_value(19))
    eng.backfill(20, true_value(20))
    eng.step()                                 # 推进一步后暂停
    h_tail = eng.states[23].copy()             # 已发布尾隐状态

    ingested = eng.ingest_batch(sc.next_batch())   # 暂停期间送 24..31
    _, expect_score = eng.rnn.step(h_tail, eng.values[24])
    assert ingested[0]["score"] == pytest.approx(expect_score, abs=1e-15)
    assert eng.scores[24] == pytest.approx(expect_score, abs=1e-15)

    eng.ingest_batch(sc.next_batch())          # 32..39，漏帧 35
    rb = eng.backfill(35, true_value(35))      # 暂停期间补交，不报错
    assert rb["index"] == 35

    results = drain(eng)
    st = eng.status()
    assert st["frame_count"] == 40 and st["missing"] == []
    assert eng.verify()["match"]
    # 页面可见的每步记录：每步 count 不超过步限，且总和等于有效+作废帧数
    for r in results[:-1]:
        assert r["recomputed"] <= 2
    commit = eng.commits[-1]
    assert sum(s["count"] for s in commit["steps"]) == (
        commit["recomputed"] + commit["voided_frames"]
    )


def test_voided_frames_are_charged_against_step_budget():
    """作废的计算计入原上限：回退后下一步仍只补 max_step 帧，预算不退还。"""
    eng = make_engine(max_step=2)
    sc = Scenario()
    for _ in range(3):
        eng.ingest_batch(sc.next_batch())
    eng.backfill(19, true_value(19))
    eng.step()                                 # 19、20 两帧已算（20 用零向量）
    eng.backfill(20, true_value(20))           # 作废这 2 帧
    assert eng.status()["voided_total"] == 2
    r = eng.step()                             # 重算仍受每步 2 帧限制
    assert r["recomputed"] == 2 and r["voided"] == 0
    assert r["cursor"] == 21
