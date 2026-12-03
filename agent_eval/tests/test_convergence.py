"""审查收敛回归：重复抑制、仅看变化、3 轮根因复核、指纹绑定状态与 run_id、
seen 按轮次滚动（修复后复现标 new）、resolved 与三态对齐。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from convergence import (FINGERPRINT_VERSION, ReviewCycleTracker, ReviewPolicy,
                         changed_findings, collect_findings,
                         finding_fingerprint, summarize_review_history)
from harness import AssertionResult, AgentAdapter, AgentRun, BatchRunner
from evalset import EvalCase


class Stub(AgentAdapter):
    def __init__(self, output):
        self.output = output

    def run(self, query, context):
        return AgentRun(query=query, final_output=self.output)


def _outcome(cid="c1", output="bad"):
    case = EvalCase(case_id=cid, query="q", severity="major",
                    response_contains=["ok"])
    return BatchRunner(Stub(output)).run_case(case)


def test_repeated_finding_is_suppressed_in_second_cycle():
    tracker = ReviewCycleTracker()
    first = tracker.record(_outcome())
    second = tracker.record(_outcome())
    assert len(first.new_findings) == 1
    assert second.new_findings == []
    assert len(second.repeated_findings) == 1
    assert second.action == "continue"


def test_third_cycle_requires_root_cause_review():
    tracker = ReviewCycleTracker(ReviewPolicy(max_cycles=3))
    tracker.record(_outcome())
    tracker.record(_outcome())
    third = tracker.record(_outcome())
    assert third.action == "root_cause_review"
    assert "停止局部修补" in third.reason


def test_resolved_cycle_stops_without_root_cause_review():
    tracker = ReviewCycleTracker(ReviewPolicy(max_cycles=1))
    decision = tracker.record(_outcome(output="ok"))
    assert decision.action == "resolved"


def test_changed_findings_only_returns_new_fingerprint():
    old = collect_findings(_outcome("a"))
    current = collect_findings(_outcome("a")) + collect_findings(_outcome("b"))
    assert [x["case_id"] for x in changed_findings(old, current)] == ["b"]


def test_fingerprint_binds_status_layer_and_run_id():
    """指纹纳入 status/layer/run_id：状态或层变化 → 指纹不同；同 run 稳定。"""
    a = AssertionResult("semantic", True, "same detail", status="failed")
    b = AssertionResult("semantic", True, "same detail", status="need_review")
    fp_a = finding_fingerprint("c1", a)
    assert fp_a == finding_fingerprint("c1", a)            # 稳定
    assert fp_a != finding_fingerprint("c1", b)            # status 变化
    assert fp_a != finding_fingerprint("c1", a, run_id="r2")  # run_id 变化
    assert fp_a != FINGERPRINT_VERSION                     # 版本不混入指纹值
    # layer 不同 → 指纹不同
    fp_layer = finding_fingerprint("c1", {"kind": "semantic",
                                          "detail": "same detail",
                                          "status": "failed",
                                          "layer": "system"})
    assert fp_layer != fp_a


def test_status_change_detected_as_changed():
    """failed → need_review 视为 changed：内容身份相同但状态不同必须重审。"""
    old = collect_findings({"case_id": "c1", "run_id": "r1", "assertions": [
        {"kind": "semantic", "status": "failed", "detail": "criteria x"}]})
    same_status = collect_findings({"case_id": "c1", "run_id": "r2", "assertions": [
        {"kind": "semantic", "status": "failed", "detail": "criteria x"}]})
    flipped = collect_findings({"case_id": "c1", "run_id": "r2", "assertions": [
        {"kind": "semantic", "status": "need_review", "detail": "criteria x"}]})
    assert changed_findings(old, same_status) == []        # 状态未变 → 不算 changed
    changed = changed_findings(old, flipped)
    assert [f["status"] for f in changed] == ["need_review"]
    assert changed[0]["fingerprint"] != old[0]["fingerprint"]


def test_seen_rolls_per_cycle_and_recurrence_is_new():
    """seen 按轮次滚动：修复（本轮无 finding）后复现 → 标 new 而非 repeated。"""
    tracker = ReviewCycleTracker(ReviewPolicy(max_cycles=10))
    first = tracker.record(_outcome())
    assert len(first.new_findings) == 1
    fixed = tracker.record(_outcome(output="ok"))
    assert fixed.action == "resolved"
    assert tracker.seen == set()
    again = tracker.record(_outcome())
    assert len(again.new_findings) == 1                    # 复现是 new
    assert again.repeated_findings == []


def test_resolved_aligned_with_three_state():
    """resolved 与三态对齐：undetermined/failed 轮次即使无 finding 也不许放行。"""
    tracker1 = ReviewCycleTracker()
    d = tracker1.record({"case_id": "c1", "case_status": "undetermined",
                         "assertions": [{"kind": "semantic", "status": "skipped",
                                         "detail": "d"}]})
    assert d.action == "continue"                          # skipped 是 finding

    tracker2 = ReviewCycleTracker()
    empty_but_failed = tracker2.record({"case_id": "c2", "case_status": "failed",
                                        "assertions": []})
    assert empty_but_failed.action == "root_cause_review"

    tracker3 = ReviewCycleTracker()
    all_passed = tracker3.record({"case_id": "c3", "case_status": "passed",
                                  "assertions": [{"kind": "no_error",
                                                  "status": "passed",
                                                  "detail": ""}]})
    assert all_passed.action == "resolved"


def test_history_counts_one_cycle_per_report_not_per_case():
    report1 = {"cases": [
        {"case_id": "a", "assertions": [{"kind": "semantic", "status": "failed", "detail": "x"}]},
        {"case_id": "b", "assertions": [{"kind": "must_call", "status": "failed", "detail": "y"}]},
    ]}
    report2 = {"cases": report1["cases"]}
    summary = summarize_review_history([report1, report2])
    assert summary["total_cycles"] == 2
    assert summary["new_findings"] == 2
    assert summary["repeated_findings"] == 2


def test_history_dict_with_run_id_changes_fingerprint():
    """dict 报告带 run_id 时纳入指纹；同 run 内仍抑制重复。"""
    report1 = {"run_id": "r1", "cases": [
        {"case_id": "a", "assertions": [{"kind": "semantic", "status": "failed",
                                         "detail": "x"}]}]}
    same_run = {"run_id": "r1", "cases": report1["cases"]}
    other_run = {"run_id": "r2", "cases": report1["cases"]}
    summary = summarize_review_history([report1, same_run])
    assert summary["repeated_findings"] == 1
    summary2 = summarize_review_history([report1, other_run])
    assert summary2["repeated_findings"] == 0
    assert summary2["new_findings"] == 2


def test_invalid_policy_rejected():
    try:
        ReviewPolicy(0)
    except ValueError:
        pass
    else:
        raise AssertionError("max_cycles=0 应拒绝")
