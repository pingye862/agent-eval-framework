"""P2 语义判分单测：judge 降级 / 校准门槛 / harness 集成（层级、跳过、失败、need_review）。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from harness import (AgentAdapter, AgentRun, BatchRunner, gate_decision)
from evalset import EvalCase
from judge import (JudgeError, OpenAICompatClient, SemanticJudge,
                   _parse_verdict, calibrate_judge, load_judge_from_env,
                   agreement_rate, cohen_kappa, JUDGE_SYSTEM_PROMPT)


# ---------- 校准统计（自 evaluator.py 迁入） ----------

def test_cohen_kappa_perfect_and_inverse():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0   # 完全反向


def test_cohen_kappa_corrects_chance_agreement():
    """一致率 0.9 但全是「机器全判 pass」的碰巧一致 → κ≈0。
    这正是二值 Spearman 会算出 1.0 假象的场景（秩全并列）。"""
    human = [1.0] * 90 + [0.0] * 10          # 金标 90% pass
    machine = [1.0] * 100                     # judge 无脑全 pass
    assert agreement_rate(machine, human) == 0.9
    assert cohen_kappa(machine, human) == pytest.approx(0.0)


def test_cohen_kappa_both_constant_identical():
    """双方边际全同标签（全 pass）：完全一致 → κ=1。"""
    assert cohen_kappa([1.0] * 100, [1.0] * 100) == 1.0


def test_agreement_rate():
    assert agreement_rate([1, 0, 1, 1], [1, 0, 0, 1]) == 0.75


class FakeClient:
    """可编程假客户端：按提示词里的关键词决定返回。"""

    def __init__(self, reply=None, fail=False):
        self.reply = reply
        self.fail = fail
        self.calls = []

    def chat(self, system, user):
        self.calls.append({"system": system, "user": user})
        if self.fail:
            raise JudgeError("网络超时")
        return self.reply


class StubAdapter(AgentAdapter):
    def run(self, query, context):
        return AgentRun(query=query, final_output=context.get("out", "好的，已为你查询到 3 款商品"))


def _case(**kw):
    kw.setdefault("judge_criteria", ["回答必须包含商品数量"])
    kw.setdefault("must_not_call", [{"tool": "__never__"}])
    return EvalCase(case_id=kw.pop("id", "c1"), query="推荐个充电宝",
                    severity=kw.pop("severity", "major"), **kw)


# ---------- 输出解析 ----------

def test_parse_plain_json():
    r = _parse_verdict('{"verdict": "pass", "evidence": ["提到了 3 款"]}')
    assert r["verdict"] == "pass" and r["evidence"] == ["提到了 3 款"]


def test_parse_with_code_fence_and_noise():
    r = _parse_verdict('好的，结果如下：\n```json\n{"verdict": "fail", "evidence": []}\n```')
    assert r["verdict"] == "fail"


def test_parse_invalid_verdict_becomes_need_review():
    assert _parse_verdict('{"verdict": "maybe", "evidence": []}')["verdict"] == "need_review"


def test_parse_garbage_becomes_need_review():
    assert _parse_verdict("我不是 JSON")["verdict"] == "need_review"


# ---------- judge 行为 ----------

def test_judge_failure_degrades_to_need_review():
    j = SemanticJudge(client=FakeClient(fail=True))
    r = j.judge("q", ["标准"], "回答")
    assert r["verdict"] == "need_review"
    assert "judge 调用降级" in r["evidence"][0]
    assert len(j.last_errors) == 1          # 失败留档


def test_judge_prompt_contains_criteria_query_output():
    c = FakeClient(reply='{"verdict": "pass", "evidence": []}')
    j = SemanticJudge(client=c)
    j.judge("问题Q", ["标准A", "标准B"], "回答R")
    user = c.calls[0]["user"]
    assert "标准A" in user and "标准B" in user and "问题Q" in user and "回答R" in user
    assert c.calls[0]["system"] == JUDGE_SYSTEM_PROMPT


def test_judge_renders_dialogue_separately_from_truncated_execution_evidence():
    c = FakeClient(reply='{"verdict": "pass", "evidence": []}')
    j = SemanticJudge(client=c)
    first_answer = "历史回答：" + "甲" * 3100 + "历史尾部"
    j.judge("首轮提问", ["须沿用前轮结果"], "末轮答复", trace={
        "retrieved": ["工具证据开头" + "乙" * 3100 + "工具证据尾部"],
        "turns": [{"query": "首轮提问", "final_output": first_answer},
                  {"query": "末轮追问", "final_output": "末轮答复"}],
    })
    target, rest = c.calls[0]["user"].split("【多轮对话】", 1)
    dialogue, evidence = rest.split("【执行证据】", 1)
    assert "【末轮用户问题】\n末轮追问" in target
    assert "【末轮 Agent 回答】\n末轮答复" in target
    assert f"第 1 轮\n用户问题：首轮提问\nAgent 回答：{first_answer}" in dialogue
    assert "第 2 轮\n用户问题：末轮追问\nAgent 回答：末轮答复" in dialogue
    assert dialogue.index("第 1 轮") < dialogue.index("第 2 轮")
    assert '"turns"' not in evidence and "历史尾部" not in evidence
    assert "工具证据开头" in evidence and "工具证据尾部" not in evidence
    assert evidence.endswith("…（已截断）")


# ---------- 校准 ----------

def test_calibrate_passes_on_perfect_labels():
    """新校准口径：perfect labels 也必须正负类各 ≥30 才给上岗。"""
    human = ["pass"] * 170 + ["fail"] * 30
    rep = calibrate_judge(list(human), human)
    assert rep.qualified and rep.agreement == 1.0 and rep.kappa == 1.0
    assert rep.need_review_count == 0 and rep.need_review_rate == 0.0
    assert rep.positive_count == 170 and rep.negative_count == 30
    # 负向锁：fail 只有 20 条（< 30）时，哪怕 100% 一致也不合格
    weak = ["pass"] * 180 + ["fail"] * 20
    rep_weak = calibrate_judge(list(weak), weak)
    assert not rep_weak.qualified
    assert any("正负类样本不足" in x for x in rep_weak.issues)


def test_calibrate_chance_agreement_fails_kappa_gate():
    """judge 无脑全判 pass：一致率 0.9（过 85% 粗筛）但 κ=0 → 不放行。"""
    human = ["pass"] * 180 + ["fail"] * 20
    machine = ["pass"] * 200
    rep = calibrate_judge(machine, human)
    assert rep.pass_agreement                    # 一致率 0.9 过粗筛
    assert not rep.pass_kappa and not rep.qualified   # κ 把碰巧一致拦下


def test_calibrate_below_agreement_gate_not_qualified():
    human = (["pass"] * 150 + ["fail"] * 50)
    machine = (["pass"] * 150 + ["fail"] * 10 + ["pass"] * 40)   # 一致率 80%
    rep = calibrate_judge(machine, human)
    assert not rep.qualified and rep.agreement == 0.8


def test_calibrate_need_review_is_a_separate_category():
    """need_review 是弃判：不纳入 κ（只在已判样本上算二值 κ），弃判率独立统计。

    已判样本 (pass150/fail30 对 pass150/fail30) 完美一致 → κ=1.0；
    全量观测一致率 0.9（20 条弃判视为不一致）；弃判率 0.1 > 0.05 → 不合格。
    """
    human = ["pass"] * 150 + ["fail"] * 50
    machine = ["pass"] * 150 + ["fail"] * 30 + ["need_review"] * 20
    rep = calibrate_judge(machine, human)
    assert rep.agreement == 0.9                      # 弃判计入一致率分母
    assert rep.kappa == 1.0                          # κ 只算已判的 180 条，完美一致
    assert rep.judged_count == 180                   # need_review 不进入 κ 样本
    assert rep.need_review_count == 20 and rep.need_review_rate == 0.1
    assert rep.pass_agreement and rep.pass_kappa     # 一致率与 κ 本身都达标
    assert not rep.qualified                         # 但弃判率超限拦下
    assert any("弃判率" in x for x in rep.issues)


def test_calibrate_all_need_review_stays_in_denominator():
    rep = calibrate_judge(["need_review"] * 200, ["fail"] * 200)
    assert rep.n == 200 and rep.need_review_count == 200 and rep.need_review_rate == 1.0
    assert rep.agreement == 0.0 and rep.kappa == 0.0 and not rep.qualified


@pytest.mark.parametrize(("machine", "human", "side"), [
    ("unknown", "fail", "machine"),
    (None, "fail", "machine"),
    ("pass", "need_review", "human"),
    ("pass", "FAIL", "human"),
])
def test_calibrate_rejects_invalid_labels(machine, human, side):
    with pytest.raises(ValueError, match=rf"{side}\[0\] 标签非法"):
        calibrate_judge([machine], [human], min_samples=1)


def test_calibrate_rejects_small_goldset():
    with pytest.raises(ValueError, match="不足 200"):
        calibrate_judge(["pass"] * 199, ["pass"] * 199)


def test_calibrate_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        calibrate_judge(["pass"], ["pass", "fail"])


# ---------- harness 集成 ----------

def test_l0_never_runs_judge():
    j = SemanticJudge(client=FakeClient(), calibrated=True)
    runner = BatchRunner(StubAdapter(), judge=j)
    o = runner.run_case(_case(), {"out": "随便"}, level="L0")
    assert j.client.calls == []          # L0 一个 LLM 调用都不能有
    assert o.assertions[-1].kind == "semantic" and o.assertions[-1].skipped
    assert o.passed                       # 跳过不影响判定


def test_uncalibrated_judge_is_skipped_at_l1():
    j = SemanticJudge(client=FakeClient())   # calibrated=False
    runner = BatchRunner(StubAdapter(), judge=j)
    o = runner.run_case(_case(), {}, level="L1")
    assert j.client.calls == []
    assert o.assertions[-1].skipped and "未通过金标校准" in o.assertions[-1].detail


def test_calibrated_judge_fail_fails_case_at_l1():
    reply = json.dumps({"verdict": "fail", "evidence": ["没提商品数量"]}, ensure_ascii=False)
    j = SemanticJudge(client=FakeClient(reply=reply), calibrated=True)
    runner = BatchRunner(StubAdapter(), judge=j)
    o = runner.run_case(_case(), {"out": "我不知道"}, level="L1")
    sem = [a for a in o.assertions if a.kind == "semantic"][0]
    assert not o.passed and not sem.skipped
    assert "语义判分不达标" in sem.detail
    assert sem.layer.value == "component"    # 语义失败归因 component


def test_calibrated_judge_pass_passes_case_at_l1():
    reply = json.dumps({"verdict": "pass", "evidence": []}, ensure_ascii=False)
    j = SemanticJudge(client=FakeClient(reply=reply), calibrated=True)
    runner = BatchRunner(StubAdapter(), judge=j)
    o = runner.run_case(_case(), {}, level="L1")
    assert o.passed


def test_need_review_does_not_hard_fail():
    reply = json.dumps({"verdict": "need_review", "evidence": ["证据不足"]}, ensure_ascii=False)
    j = SemanticJudge(client=FakeClient(reply=reply), calibrated=True)
    runner = BatchRunner(StubAdapter(), judge=j)
    o = runner.run_case(_case(), {}, level="L2")
    assert o.passed                          # 转人工但不硬判
    assert "证据不足转人工" in [a for a in o.assertions if a.kind == "semantic"][0].detail


def test_no_judge_criteria_no_semantic_assertion():
    j = SemanticJudge(client=FakeClient(), calibrated=True)
    runner = BatchRunner(StubAdapter(), judge=j)
    o = runner.run_case(EvalCase(case_id="c2", query="q", severity="minor"), {}, level="L1")
    assert all(a.kind != "semantic" for a in o.assertions)


def test_run_all_level_flows_to_semantic_and_report_stats():
    ok_reply = json.dumps({"verdict": "pass", "evidence": []}, ensure_ascii=False)
    bad_reply = json.dumps({"verdict": "fail", "evidence": ["不达标"]}, ensure_ascii=False)
    j = SemanticJudge(client=FakeClient(), calibrated=True,
                      cache_judgments=False)   # 两次用例内容相同，关缓存避免串判定
    runner = BatchRunner(StubAdapter(), judge=j)
    cases = [_case(id="c1"), _case(id="c2")]
    # 用两轮调用分别模拟 pass/fail
    j.client.reply = ok_reply
    r1 = runner.run_all(cases[:1], level="L1")
    j.client.reply = bad_reply
    r2 = runner.run_all(cases[1:], level="L1")
    assert r1.semantic_stats()["failed"] == 0 and r1.semantic_stats()["judged"] == 1
    assert r2.semantic_stats()["failed"] == 1
    assert "P2 语义判分" in r2.text()


def test_semantic_fail_in_blocker_blocks_gate():
    reply = json.dumps({"verdict": "fail", "evidence": ["不达标"]}, ensure_ascii=False)
    j = SemanticJudge(client=FakeClient(reply=reply), calibrated=True)
    runner = BatchRunner(StubAdapter(), judge=j)
    r = runner.run_all([_case(id="b1", severity="blocker")], level="L1")
    ok, reasons = gate_decision(r)
    assert not ok and any("blocker" in x for x in reasons)


# ---------- 环境变量加载 ----------

def test_load_judge_from_env_missing(monkeypatch):
    for k in ("EVAL_MODEL_URL", "EVAL_MODEL_NAME", "EVAL_MODEL_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert load_judge_from_env() is None


def test_load_judge_from_env_full(monkeypatch):
    monkeypatch.setenv("EVAL_MODEL_URL", "https://api.example.com/v1/chat/completions")
    monkeypatch.setenv("EVAL_MODEL_NAME", "test-model")
    monkeypatch.setenv("EVAL_MODEL_KEY", "sk-test")
    j = load_judge_from_env()
    assert isinstance(j, SemanticJudge)
    assert j.client.model == "test-model" and j.client.api_key == "sk-test"


def test_openai_client_direct_opener():
    c = OpenAICompatClient("https://api.example.com/v1/chat/completions", "k", "m")
    assert c.base_url.endswith("chat/completions")


# ---------- judge 缓存与重试 ----------

def test_judge_cache_hits_on_identical_input():
    c = FakeClient(reply='{"verdict": "pass", "evidence": []}')
    j = SemanticJudge(client=c)
    a = j.judge("q", ["标准"], "回答")
    b = j.judge("q", ["标准"], "回答")
    assert a == b and len(c.calls) == 1       # pass^k 复跑不重复烧 token


def test_judge_cache_does_not_hide_different_output():
    c = FakeClient(reply='{"verdict": "pass", "evidence": []}')
    j = SemanticJudge(client=c)
    j.judge("q", ["标准"], "回答A")
    j.judge("q", ["标准"], "回答B")
    assert len(c.calls) == 2


def test_judge_cache_distinguishes_earlier_turns_with_identical_final_answer():
    class MultiTurnAdapter(AgentAdapter):
        def run(self, query, context):
            output = context["first_answer"] if query == "首轮提问" else "相同末轮答复"
            return AgentRun(query=query, final_output=output)

    c = FakeClient(reply='{"verdict": "pass", "evidence": []}')
    runner = BatchRunner(MultiTurnAdapter(), judge=SemanticJudge(client=c, calibrated=True))
    case = EvalCase(case_id="multi", severity="major", query="首轮提问",
                    turns=[{"query": "末轮追问"}], judge_criteria=["须沿用前轮结果"])

    runner.run_case(case, {"first_answer": "首轮回答 A"}, level="L1")
    runner.run_case(case, {"first_answer": "首轮回答 A"}, level="L1")
    assert len(c.calls) == 1
    c.reply = '{"verdict": "fail", "evidence": ["未沿用前轮结果"]}'
    outcome = runner.run_case(case, {"first_answer": "首轮回答 B"}, level="L1")
    assert len(c.calls) == 2
    assert "首轮回答 A" in c.calls[0]["user"] and "首轮回答 B" in c.calls[1]["user"]
    assert all("【末轮用户问题】\n末轮追问" in call["user"] for call in c.calls)
    assert not outcome.passed


def test_judge_need_review_not_cached():
    bad = FakeClient(reply='{"verdict": "need_review", "evidence": ["证据不足"]}')
    j = SemanticJudge(client=bad)
    j.judge("q", ["标准"], "回答")
    bad.reply = '{"verdict": "pass", "evidence": []}'
    assert j.judge("q", ["标准"], "回答")["verdict"] == "pass"
    assert len(bad.calls) == 2                  # 网络/证据恢复后允许重判


class _FakeResp:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps({"choices": [{"message": {
            "content": '{"verdict": "pass", "evidence": []}'}}]}).encode("utf-8")


def _patched_opener(monkeypatch, fail_times):
    """让 opener.open 前 fail_times 次抛超时，之后返回正常响应。"""
    import judge as jmod
    state = {"n": 0}

    class Opener:
        def open(self, req, timeout=None):
            state["n"] += 1
            if state["n"] <= fail_times:
                raise OSError("瞬时超时")
            return _FakeResp()

    monkeypatch.setattr(jmod.urllib.request, "build_opener", lambda *a: Opener())
    return state


def test_openai_compat_client_reuses_opener(monkeypatch):
    import judge as jmod
    calls = {"build": 0}
    real = jmod.urllib.request.build_opener

    def counting(*a):
        calls["build"] += 1
        return real(*a)

    monkeypatch.setattr(jmod.urllib.request, "build_opener", counting)
    OpenAICompatClient("https://x/v1/chat/completions", "k", "m", backoff_base=0)
    assert calls["build"] == 1


def test_openai_compat_client_does_not_retry_4xx(monkeypatch):
    """401/400 等配置错误立即失败，不浪费重试与退避时间。"""
    import urllib.error
    import judge as jmod
    state = {"n": 0}

    class Opener:
        def open(self, req, timeout=None):
            state["n"] += 1
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(jmod.urllib.request, "build_opener", lambda *a: Opener())
    c = OpenAICompatClient("https://x/v1/chat/completions", "bad", "m",
                           retries=2, backoff_base=0)
    with pytest.raises(JudgeError, match="不重试"):
        c.chat("s", "u")
    assert state["n"] == 1


def test_openai_compat_client_retries_5xx_with_backoff(monkeypatch):
    """5xx 有限重试且按指数退避，成功后不降级。"""
    import urllib.error
    import judge as jmod
    state = {"n": 0, "sleeps": []}

    class Opener:
        def open(self, req, timeout=None):
            state["n"] += 1
            if state["n"] <= 2:
                raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", {}, None)
            return _FakeResp()

    monkeypatch.setattr(jmod.urllib.request, "build_opener", lambda *a: Opener())
    monkeypatch.setattr(jmod.time, "sleep", lambda s: state["sleeps"].append(s))
    c = OpenAICompatClient("https://x/v1/chat/completions", "k", "m",
                           retries=2, backoff_base=0.25)
    assert json.loads(c.chat("s", "u"))["verdict"] == "pass"
    assert state["n"] == 3 and state["sleeps"] == [0.25, 0.5]


def test_judge_retry_then_succeeds(monkeypatch):
    state = _patched_opener(monkeypatch, fail_times=2)
    c = OpenAICompatClient("https://x/v1/chat/completions", "k", "m", retries=2)
    j = SemanticJudge(client=c)
    assert j.judge("q", ["标准"], "回答")["verdict"] == "pass"
    assert state["n"] == 3


def test_judge_all_retries_fail_degrades(monkeypatch):
    state = _patched_opener(monkeypatch, fail_times=99)
    c = OpenAICompatClient("https://x/v1/chat/completions", "k", "m", retries=1)
    j = SemanticJudge(client=c)
    r = j.judge("q", ["标准"], "回答")
    assert r["verdict"] == "need_review" and "重试" in r["evidence"][0]
    assert state["n"] == 2


# ---------- 断言显式状态 ----------

def test_result_status_is_explicit_not_parsed_from_detail():
    from harness import AssertionResult
    assert AssertionResult("x", True, "").result_status() == "passed"
    assert AssertionResult("x", False, "失败").result_status() == "failed"
    assert AssertionResult("x", True, "跳过", skipped=True).result_status() == "skipped"
    assert AssertionResult("x", True, "随便什么文案", skipped=True,
                           status="need_review").result_status() == "need_review"


def test_semantic_stats_and_review_cases_use_status():
    reply = json.dumps({"verdict": "need_review", "evidence": ["证据不足"]},
                       ensure_ascii=False)
    j = SemanticJudge(client=FakeClient(reply=reply), calibrated=True)
    runner = BatchRunner(StubAdapter(), judge=j)
    r = runner.run_all([_case()], level="L1")
    assert r.semantic_stats()["need_review"] == 1
    assert len(r.review_cases()) == 1
    assert "待复核" in r.text()


def test_repeat_keeps_multi_turn_trajectories():
    from harness import write_snapshots
    import tempfile
    j = SemanticJudge(client=FakeClient(reply='{"verdict": "pass", "evidence": []}'),
                      calibrated=True)
    runner = BatchRunner(StubAdapter(), judge=j)
    c = EvalCase(case_id="m1", query="q1", severity="major",
                 turns=[{"query": "q2", "response_contains": ["好的"]}])
    r = runner.run_all([c], level="L1", repeat=3)
    assert r.outcomes[0].runs is not None and len(r.outcomes[0].runs) == 2
    with tempfile.TemporaryDirectory() as d:
        n = write_snapshots(f"{d}/s.jsonl", r)
        assert n == 2, f"复跑后快照应保留 2 轮，实际 {n}"


def test_snapshot_records_semantic_evidence():
    from harness import write_snapshots
    import tempfile
    reply = json.dumps({"verdict": "fail", "evidence": ["没给数量"]}, ensure_ascii=False)
    j = SemanticJudge(client=FakeClient(reply=reply), calibrated=True)
    runner = BatchRunner(StubAdapter(), judge=j)
    r = runner.run_all([_case()], level="L1")
    with tempfile.TemporaryDirectory() as d:
        p = f"{d}/s.jsonl"
        write_snapshots(p, r)
        rec = json.loads(open(p, encoding="utf-8").readline())
        assert rec["semantic"][0]["status"] == "failed"
        assert "语义判分不达标" in rec["semantic"][0]["detail"]
