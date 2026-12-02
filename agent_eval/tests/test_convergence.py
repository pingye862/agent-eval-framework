"""审查收敛回归：重复抑制、仅看变化、3 轮根因复核。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from convergence import (ReviewCycleTracker, ReviewPolicy, changed_findings,
                         collect_findings, summarize_review_history)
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


def test_invalid_policy_rejected():
    try:
        ReviewPolicy(0)
    except ValueError:
        pass
    else:
        raise AssertionError("max_cycles=0 应拒绝")
