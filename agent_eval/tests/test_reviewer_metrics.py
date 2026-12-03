"""Reviewer 质量指标回归：误报、漏报（仅全量核查后计算）、重复报告与人工处置。"""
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


def _event(fid, truth, disposition="fixed", cycle=1, layer="component",
           case_id="c1", **kw):
    e = {"case_id": case_id, "finding_id": fid, "ground_truth": truth,
         "disposition": disposition, "cycle": cycle, "layer": layer}
    e.update(kw)
    return e


def test_metrics_compute_precision_and_false_negative_rate():
    """精确率来自 finding 标签；漏报率来自全量核查审计记录。"""
    metrics = reviewer_quality([
        _event("f1", "true_positive"),
        _event("f2", "false_positive", "rejected"),
        _event("f3", "missed", "not_important"),
        {"type": "audit", "audited": 100, "missed_found": 5, "coverage": 1.0},
    ])
    assert metrics["precision"] == 0.5
    assert metrics["false_negative_rate"] == 0.05
    assert metrics["audit_coverage"] == 1.0
    assert metrics["audit_sample_size"] == 100
    assert metrics["audit_missed_found"] == 5
    assert metrics["dispositions"]["rejected"] == 1


def test_false_negative_rate_is_none_without_full_audit():
    """漏报率红线：未核查 / 抽样未全量核查一律 None，并附覆盖率与样本量。"""
    metrics = reviewer_quality([_event("f1", "true_positive")])
    assert metrics["false_negative_rate"] is None
    assert metrics["audit_coverage"] is None
    assert metrics["audit_sample_size"] == 0
    assert "未经全量核查" in format_reviewer_quality(metrics)

    # 抽样只核查了 30% —— 不能把 30% 样本的漏报外推成整体漏报率
    partial = reviewer_quality([
        _event("f1", "true_positive"),
        {"type": "audit", "audited": 30, "missed_found": 2, "coverage": 0.3},
    ])
    assert partial["false_negative_rate"] is None
    assert partial["audit_coverage"] == 0.3
    assert partial["audit_sample_size"] == 30


def test_layer_false_negative_requires_layer_audit():
    metrics = reviewer_quality([
        _event("f1", "true_positive", layer="trajectory"),
        {"type": "audit", "audited": 50, "missed_found": 3, "coverage": 1.0,
         "layer": "trajectory"},
    ])
    assert metrics["by_layer"]["trajectory"]["false_negative_rate"] == 0.06
    # 无标签的层不进 by_layer（漏报审计也只有标注过的层才展示）
    assert "component" not in metrics["by_layer"]


def test_duplicate_only_within_same_cycle_same_finding():
    """重复报告仅同 cycle 同 (case_id, finding_id)；跨 cycle 复核不算重复。"""
    metrics = reviewer_quality([
        _event("f1", "true_positive", cycle=1),
        _event("f1", "true_positive", cycle=1),      # 同 cycle 重复 → 计 1
    ])
    assert metrics["duplicate_reports"] == 1
    assert metrics["duplicate_report_rate"] == 0.5

    cross = reviewer_quality([
        _event("f1", "true_positive", cycle=1),
        _event("f1", "true_positive", cycle=2),      # 跨 cycle 复核 → 不计
    ])
    assert cross["duplicate_reports"] == 0

    other_case = reviewer_quality([
        _event("f1", "true_positive", cycle=1, case_id="c1"),
        _event("f1", "true_positive", cycle=1, case_id="c2"),  # 不同 case → 不计
    ])
    assert other_case["duplicate_reports"] == 0


def test_avg_cycles_to_fix_uses_fix_minus_first_seen():
    metrics = reviewer_quality([
        _event("f1", "true_positive", "rejected", cycle=1),
        _event("f1", "true_positive", "fixed", cycle=3),   # 3 - 1 = 2
        _event("f2", "false_positive", "fixed", cycle=2),  # 2 - 2 = 0
    ])
    assert metrics["avg_cycles_to_fix"] == 1.0

    never_fixed = reviewer_quality([_event("f1", "true_positive", "rejected", cycle=2)])
    assert never_fixed["avg_cycles_to_fix"] is None


def test_empty_feedback_returns_null_not_zero():
    metrics = reviewer_quality([])
    assert metrics["precision"] is None
    assert metrics["false_negative_rate"] is None
    assert "尚无人工标签" in format_reviewer_quality(metrics)


def test_layer_breakdown_only_contains_labeled_layers():
    metrics = reviewer_quality([_event("f1", "true_positive", layer="trajectory")])
    assert set(metrics["by_layer"]) == {"trajectory"}


def test_fingerprint_validation_and_consistency():
    # 非法指纹（非 16 位 hex）直接拒绝
    with pytest.raises(ValueError, match="fingerprint 非法"):
        validate_feedback([_event("f1", "true_positive", fingerprint="xyz")])
    # 同一 (case_id, finding_id) 指纹自相矛盾 → 拒绝
    with pytest.raises(ValueError, match="fingerprint 不一致"):
        validate_feedback([
            _event("f1", "true_positive", cycle=1,
                   fingerprint="0123456789abcdef"),
            _event("f1", "true_positive", cycle=2,
                   fingerprint="fedcba9876543210"),
        ])
    # 一致的指纹合法通过
    ok = validate_feedback([
        _event("f1", "true_positive", cycle=1, fingerprint="0123456789abcdef"),
        _event("f1", "true_positive", cycle=2, fingerprint="0123456789abcdef"),
    ])
    assert ok[0]["fingerprint"] == "0123456789abcdef"


def test_audit_record_validation():
    with pytest.raises(ValueError):
        validate_feedback([{"type": "audit", "audited": -1, "missed_found": 0}])
    with pytest.raises(ValueError):
        validate_feedback([{"type": "audit", "audited": 5, "missed_found": 9}])
    with pytest.raises(ValueError):
        validate_feedback([{"type": "audit", "audited": 5, "missed_found": 0,
                            "coverage": 1.5}])
    ok = validate_feedback([{"type": "audit", "audited": 0, "missed_found": 0}])
    assert ok[0]["type"] == "audit"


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
    assert payload["reviewer_metrics"]["false_negative_rate"] is None
    assert payload["review_convergence"] == {}
