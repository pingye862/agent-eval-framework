"""Reviewer 质量指标回归：误报、漏报、重复报告与人工处置。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from harness import AgentAdapter, AgentRun, BatchRunner, report_to_dict
from evalset import EvalCase
from reviewer_metrics import (format_reviewer_quality, load_review_feedback,
                              reviewer_quality, validate_feedback)


class Stub(AgentAdapter):
    def run(self, query, context):
        return AgentRun(query=query, final_output="ok")


def _event(fid, truth, disposition="fixed", cycle=1, layer="component"):
    return {"case_id": "c1", "finding_id": fid, "ground_truth": truth,
            "disposition": disposition, "cycle": cycle, "layer": layer}


def test_metrics_compute_precision_and_false_negative_rate():
    metrics = reviewer_quality([
        _event("f1", "true_positive"),
        _event("f2", "false_positive", "rejected"),
        _event("f3", "missed", "not_important"),
    ])
    assert metrics["precision"] == 0.5
    assert metrics["false_negative_rate"] == 0.5
    assert metrics["dispositions"]["rejected"] == 1


def test_duplicate_finding_ids_count_as_repeat_reports():
    metrics = reviewer_quality([
        _event("f1", "true_positive", cycle=1),
        _event("f1", "true_positive", cycle=2),
    ])
    assert metrics["duplicate_reports"] == 1
    assert metrics["duplicate_report_rate"] == 0.5
    assert metrics["avg_cycles_to_fix"] == 1.5


def test_empty_feedback_returns_null_not_zero():
    metrics = reviewer_quality([])
    assert metrics["precision"] is None
    assert metrics["false_negative_rate"] is None
    assert "尚无人工标签" in format_reviewer_quality(metrics)


def test_layer_breakdown_only_contains_labeled_layers():
    metrics = reviewer_quality([_event("f1", "true_positive", layer="trajectory")])
    assert set(metrics["by_layer"]) == {"trajectory"}


def test_feedback_file_roundtrip_and_validation(tmp_path):
    p = tmp_path / "feedback.json"
    p.write_text(json.dumps([_event("f1", "true_positive")]), encoding="utf-8")
    assert load_review_feedback(p)[0]["finding_id"] == "f1"
    with pytest.raises(ValueError):
        validate_feedback([_event("f1", "unknown")])


def test_report_json_contains_reviewer_metrics():
    case = EvalCase(case_id="c1", query="q", severity="major",
                    response_contains=["ok"])
    report = BatchRunner(Stub()).run_all([case])
    report.review_feedback = [_event("f1", "true_positive")]
    payload = report_to_dict(report)
    assert payload["reviewer_metrics"]["precision"] == 1.0
    assert payload["review_convergence"] == {}
