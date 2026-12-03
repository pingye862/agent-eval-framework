"""整体诊断整改的负向回归锁。

这些用例专门验证「不能再出现」的假绿/误判路径；原有正向功能测试保持不变。
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness import (AgentAdapter, AgentRun, BatchRunner, EvalCase,
                     compare_reports, gate_decision, report_to_dict)
from evalset import load_evalset
from incidents import replay_incidents
from review import review_fingerprint


ROOT = Path(__file__).resolve().parents[2]


class StubAdapter(AgentAdapter):
    def __init__(self, output="ok", tools=None):
        self.output = output
        self.tools = tools or []

    def run(self, query, context):
        return AgentRun(query=query, final_output=self.output,
                        tool_calls=list(self.tools))


def _case(cid="c1", **kw):
    if not any(k in kw for k in ("must_call", "must_not_call", "response_contains",
                                 "state_after", "judge_criteria", "tool_result_used",
                                 "output_grounded_in", "turns")):
        kw["must_not_call"] = [{"tool": "__never__"}]
    return EvalCase(case_id=cid, query=kw.pop("query", "q"),
                    severity=kw.pop("severity", "major"), **kw)


def test_zero_assertion_case_is_undetermined_and_blocks_gate():
    c = EvalCase(case_id="EMPTY", query="q", severity="blocker")
    r = BatchRunner(StubAdapter()).run_all([c])
    assert r.outcomes[0].case_status == "undetermined"
    assert r.outcomes[0].passed is False
    ok, reasons = gate_decision(r)
    assert ok is False
    assert any("未声明任何判分断言" in x for x in reasons)


def test_load_evalset_rejects_zero_assertion_case(tmp_path):
    p = tmp_path / "e.json"
    p.write_text(json.dumps([{"id": "E", "query": "q", "severity": "blocker"}]),
                 encoding="utf-8")
    with pytest.raises(ValueError, match="没有任何有效判分断言"):
        load_evalset(p)


def test_non_blocker_failure_blocks_default_gate():
    cases = [_case(f"M{i}", response_contains=["NEVER"]) for i in range(3)]
    r = BatchRunner(StubAdapter()).run_all(cases)
    assert r.success_rate == 0.0
    ok, reasons = gate_decision(r)
    assert ok is False
    assert any("非 blocker 失败" in x or "最低质量线" in x for x in reasons)


@pytest.mark.parametrize("baseline", [float("nan"), float("inf"), -0.1, 1.1, 0.0])
def test_invalid_or_zero_baseline_cannot_disable_gate(baseline):
    r = BatchRunner(StubAdapter()).run_all(
        [_case("M", response_contains=["NEVER"])])
    ok, reasons = gate_decision(r, baseline_rate=baseline)
    assert ok is False


def test_undetermined_cannot_be_reported_as_newly_fixed():
    def rep(status, rate, determined):
        return {"env": "staging", "success_rate": rate,
                "determined_total": determined, "undetermined_total": 1 - determined,
                "cases": [{"id": "C0", "case_hash": "h", "severity": "blocker",
                           "case_status": status, "passed": status == "passed",
                           "flaky": False}]}
    d = compare_reports(rep("failed", 0.0, 1), rep("undetermined", 1.0, 0))
    assert d["verdict"].startswith("invalid")
    assert d["newly_fixed"] == []


def test_fingerprint_mismatch_invalidates_comparison():
    old = report_to_dict(BatchRunner(StubAdapter()).run_all(
        [_case("C", response_contains=["ok"])], level="L0"))
    new = report_to_dict(BatchRunner(StubAdapter()).run_all(
        [_case("C", response_contains=["ok"])], level="L2", repeat=5))
    new["success_rate"] = 1.0
    old["success_rate"] = 0.7
    d = compare_reports(old, new)
    assert d["fingerprint_mismatch"] is True
    assert d["verdict"].startswith("invalid")


def test_repeat_keeps_need_review_signal():
    class UnstableJudge:
        calibrated = True

        def __init__(self):
            self.n = 0

        def judge(self, query, criteria, output, trace=None):
            self.n += 1
            return {"verdict": "need_review" if self.n == 2 else "pass",
                    "evidence": []}

    c = _case("R", judge_criteria=["x"])
    r = BatchRunner(StubAdapter(), judge=UnstableJudge()).run_all(
        [c], level="L1", repeat=2)
    o = r.outcomes[0]
    assert any(a.result_status() == "need_review" for a in o.assertions)
    assert o.state_unstable is True
    assert o.review_required is True
    assert gate_decision(r)[0] is False


def test_signoff_fingerprint_binds_case_definition():
    c1 = _case("S", judge_criteria=["old criterion"])
    c2 = _case("S", judge_criteria=["new criterion"])
    r1 = BatchRunner(StubAdapter()).run_all([c1], level="L1")
    r2 = BatchRunner(StubAdapter()).run_all([c2], level="L1")
    assert review_fingerprint(r1.review_queue()[0], r1) \
        != review_fingerprint(r2.review_queue()[0], r2)


def test_reject_signoff_cannot_be_overridden_by_later_approve():
    from review import ReviewSignoff, SignoffSet
    r = BatchRunner(StubAdapter()).run_all(
        [_case("S", judge_criteria=["x"])], level="L1")
    fp = review_fingerprint(r.review_queue()[0], r)
    s = SignoffSet([
        ReviewSignoff("S", fp, "reject", "reviewer-a"),
        ReviewSignoff("S", fp, "approve", "reviewer-b"),
    ])
    assert s.status("S", fp) == "reject"
    assert gate_decision(r, signoffs=s)[0] is False


def test_incident_replay_validates_expected_layer_and_gate(tmp_path):
    path = tmp_path / "incidents.json"
    path.write_text(json.dumps([{
        "incident_id": "INC-1", "source": "incident_review",
        "missed_by": ["response_contains"], "root_cause": "历史事故",
        "expected_layer": "component", "fixed_at": "v1",
        "case": {"id": "IC-1", "query": "q", "severity": "blocker",
                 "response_contains": ["ok"]},
    }], ensure_ascii=False), encoding="utf-8")
    result = replay_incidents(path, BatchRunner(StubAdapter("ok")))
    assert result["gate_ok"] is False
    assert result["incidents"][0]["passed"] is False
    assert any("期望层" in x for x in result["gate_reasons"])


def test_incident_failure_blocks_cli_exit_code(tmp_path):
    root = Path(__file__).resolve().parents[2]
    cli = root / "agent_eval" / "examples" / "demo_project" / "run_eval.py"
    incidents = tmp_path / "incidents.json"
    incidents.write_text(json.dumps([{
        "incident_id": "INC-CLI", "source": "incident_review",
        "missed_by": ["response_contains"], "root_cause": "诊断用例",
        "expected_layer": "trajectory", "fixed_at": "v1",
        "case": {"id": "IC-CLI", "query": "q", "severity": "blocker",
                 "response_contains": ["NEVER_PRESENT"]},
    }], ensure_ascii=False), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(cli), "--fixed", "--gate", "--no-strict-review",
         "--replay-incidents", str(incidents)],
        cwd=str(root), capture_output=True, text=True, timeout=60)
    assert proc.returncode == 1
    assert "事故回归" in proc.stdout


# ---------- 第三批整改：接地边界 / 漏报抽样 / 状态变化 / 统计 promote / 打包 ----------

def test_short_explicit_value_does_not_substring_match():
    """显式值必须 token/边界匹配："20" 不得命中 "2024" / "120"；全角/千分位兼容保留。"""
    from harness import ToolCallRecord
    tool = [ToolCallRecord("t", result={"value": 20})]
    a = BatchRunner(StubAdapter("该功能于 2024 年上线，共 120 条规则",
                                tools=tool)).run_all(
        [_case("SHORT", tool_result_used=[
            {"tool": "t", "values": ["20"], "min_values": 1}])])
    assert not a.passed
    assert any("tool_result_used" in d for d in a.outcomes[0].failed_details())

    b = BatchRunner(StubAdapter("数量是 20", tools=tool)).run_all(
        [_case("SHORT-OK", tool_result_used=[
            {"tool": "t", "values": ["20"], "min_values": 1}])])
    assert b.passed

    # 千分位 / 全角兼容仍命中："5999" 命中 "5,999"，"６.１" 命中 "6.1"
    c = BatchRunner(StubAdapter("售价 5,999 元，屏幕 ６.１ 英寸")).run_all(
        [_case("NORM", output_grounded_in={"values": ["5999", "６.１"],
                                           "min_values": 2})])
    assert c.passed

    # 小数点属于数字内部："20" 不得命中 "20.5"
    d = BatchRunner(StubAdapter("结果是 20.5", tools=tool)).run_all(
        [_case("DEC", tool_result_used=[
            {"tool": "t", "values": ["20"], "min_values": 1}])])
    assert not d.passed


def test_compare_reports_promote_requires_statistical_evidence():
    """promote 不再仅凭固定 pp 阈值：样本不足 / 95%CI 重叠 → hold。"""

    def _dump(rate, n):
        return {"total": n, "determined_total": n,
                "passed": round(rate * n), "success_rate": rate,
                "cases": [{"id": f"c{i}", "case_hash": f"h-c{i}",
                           "severity": "major", "passed": True, "flaky": False}
                          for i in range(n)]}

    # 样本不足（n=10，+15pp）→ hold，不允许 promote
    small = compare_reports(_dump(0.70, 10), _dump(0.85, 10))
    assert small["verdict"].startswith("hold")
    assert small["promote_stats"]["sufficient_samples"] is False

    # 样本够但 CI 重叠（30 条上 60%→70%）→ hold
    overlap = compare_reports(_dump(0.60, 30), _dump(0.70, 30))
    assert overlap["verdict"].startswith("hold")
    assert overlap["promote_stats"]["ci_overlap"] is True

    # 样本充足且 CI 分离（200 条上 50%→90%）→ promote
    solid = compare_reports(_dump(0.50, 200), _dump(0.90, 200))
    assert solid["verdict"].startswith("promote")
    assert solid["promote_stats"]["sufficient_samples"] is True
    assert solid["promote_stats"]["ci_overlap"] is False


def test_replay_gate_promote_requires_samples():
    """ReplayRunner.gate 提供样本量时，promote 需样本量与 CI 双达标。"""
    from replay import ReplayRunner
    from models import GateVerdict
    r = ReplayRunner(lambda s: 0.0)
    # +15pp 但 n=10 → hold
    assert r.gate(0.50, 0.65, n_baseline=10, n_replay=10) == GateVerdict.HOLD
    # +40pp 且 n=200、CI 分离 → promote
    assert r.gate(0.50, 0.90, n_baseline=200, n_replay=200) == GateVerdict.PROMOTE
    # 不提供样本量时保持原行为（调用方自担风险）
    assert r.gate(0.50, 0.65) == GateVerdict.PROMOTE


def test_reviewer_false_negative_requires_full_audit():
    """漏报率仅随机抽样全量核查后计算；未核查返回 None 并附覆盖率/样本量。"""
    from reviewer_metrics import reviewer_quality
    event = {"case_id": "c1", "finding_id": "f1", "cycle": 1,
             "ground_truth": "true_positive", "disposition": "fixed"}
    metrics = reviewer_quality([event])
    assert metrics["false_negative_rate"] is None
    assert metrics["audit_coverage"] is None
    assert metrics["audit_sample_size"] == 0
    partial = reviewer_quality(
        [event, {"type": "audit", "audited": 30, "missed_found": 2,
                 "coverage": 0.3}])
    assert partial["false_negative_rate"] is None
    assert partial["audit_coverage"] == 0.3
    full = reviewer_quality(
        [event, {"type": "audit", "audited": 100, "missed_found": 3,
                 "coverage": 1.0}])
    assert full["false_negative_rate"] == 0.03


def test_finding_status_change_is_detected():
    """finding 指纹绑定状态：failed → need_review 必须识别为变化。"""
    from convergence import changed_findings, collect_findings
    old = collect_findings({"case_id": "c1", "run_id": "r1", "assertions": [
        {"kind": "semantic", "status": "failed", "detail": "criteria"}]})
    new = collect_findings({"case_id": "c1", "run_id": "r1", "assertions": [
        {"kind": "semantic", "status": "need_review", "detail": "criteria"}]})
    assert old[0]["fingerprint"] != new[0]["fingerprint"]
    changed = changed_findings(old, new)
    assert len(changed) == 1 and changed[0]["status"] == "need_review"


def test_package_import_from_repo_root():
    """打包整改：仓库根直接 import agent_eval.harness / from agent_eval import
    agent_eval_lib 必须成功，且与顶层模块路径下的 CLI 互不影响。"""
    code = ("import agent_eval.harness as h;"
            "from agent_eval import agent_eval_lib as lib;"
            "from agent_eval import BatchRunner, gate_decision, compare_reports;"
            "assert h.BatchRunner is BatchRunner;"
            "assert lib.gate_decision is gate_decision;"
            "print('ok')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert "ok" in proc.stdout


def test_docs_do_not_hardcode_test_count():
    """文档不得写死 230：测试条数一律动态说明，以 --collect-only 实测为准。"""
    docs = [ROOT / "README.md", ROOT / "agent_eval" / "README.md",
            ROOT / "docs" / "test-inventory.md"]
    for p in docs:
        text = p.read_text(encoding="utf-8")
        assert "230" not in text, f"{p.name} 仍写死测试条数 230"
        assert "collect-only" in text, f"{p.name} 缺少动态口径说明"


def test_cli_still_runs_after_packaging():
    """__init__.py / pyproject 落地后，demo CLI 依旧可用（顶层互导不受影响）。"""
    cli = ROOT / "agent_eval" / "examples" / "demo_project" / "run_eval.py"
    proc = subprocess.run([sys.executable, str(cli), "--gate",
                           "--no-strict-review"],
                          cwd=str(ROOT), capture_output=True, text=True,
                          timeout=60)
    assert proc.returncode in (0, 1)
    assert "回放判定" in proc.stdout or "成功率" in proc.stdout
