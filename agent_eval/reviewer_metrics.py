"""Reviewer 质量指标：既看漏判，也看噪声、重复报告和收敛成本。

人工反馈文件是一个 JSON 数组，每条代表一个 finding 的人工核验结果：
    {
      "case_id": "C-001",
      "finding_id": "F-001",
      "cycle": 1,
      "ground_truth": "true_positive",  # true_positive / false_positive / missed
      "disposition": "fixed",           # fixed / rejected / intentional / not_important
      "layer": "component",
      "note": "可选"
    }

指标只在有真实人工标签时计算；没有数据返回 None，不编造比例。
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

VALID_TRUTH = ("true_positive", "false_positive", "missed")
VALID_DISPOSITION = ("fixed", "rejected", "intentional", "not_important")
VALID_LAYERS = ("system", "trajectory", "component")


def validate_feedback(events: list[dict]) -> list[dict]:
    if not isinstance(events, list):
        raise ValueError("reviewer 反馈应为数组")
    out = []
    for i, raw in enumerate(events):
        if not isinstance(raw, dict):
            raise ValueError(f"reviewer 反馈第 {i} 条应为对象")
        case_id = str(raw.get("case_id") or "").strip()
        finding_id = str(raw.get("finding_id") or "").strip()
        truth = raw.get("ground_truth")
        disposition = raw.get("disposition")
        layer = raw.get("layer") or ""
        if not case_id or not finding_id:
            raise ValueError(f"reviewer 反馈第 {i} 条缺少 case_id / finding_id")
        if truth not in VALID_TRUTH:
            raise ValueError(f"reviewer 反馈第 {i} 条 ground_truth 非法: {truth!r}")
        if disposition not in VALID_DISPOSITION:
            raise ValueError(f"reviewer 反馈第 {i} 条 disposition 非法: {disposition!r}")
        if layer and layer not in VALID_LAYERS:
            raise ValueError(f"reviewer 反馈第 {i} 条 layer 非法: {layer!r}")
        cycle = raw.get("cycle", 1)
        if not isinstance(cycle, int) or isinstance(cycle, bool) or cycle < 1:
            raise ValueError(f"reviewer 反馈第 {i} 条 cycle 应为 ≥1 的整数")
        out.append({
            "case_id": case_id, "finding_id": finding_id, "cycle": cycle,
            "ground_truth": truth, "disposition": disposition,
            "layer": layer, "note": str(raw.get("note") or ""),
        })
    return out


def load_review_feedback(path: str | Path) -> list[dict]:
    return validate_feedback(json.loads(Path(path).read_text(encoding="utf-8")))


def _rate(num: int, den: int):
    return round(num / den, 4) if den else None


def reviewer_quality(events: list[dict], review_history: dict | None = None) -> dict:
    """计算 reviewer 质量。未提供人工标签时只返回计数与 None。"""
    events = validate_feedback(events)
    truth = Counter(e["ground_truth"] for e in events)
    dispositions = Counter(e["disposition"] for e in events)
    by_layer = {}
    for layer in VALID_LAYERS:
        subset = [e for e in events if e["layer"] == layer]
        if not subset:
            continue
        c = Counter(e["ground_truth"] for e in subset)
        reported = c["true_positive"] + c["false_positive"]
        actual = c["true_positive"] + c["missed"]
        by_layer[layer] = {
            "labeled": len(subset),
            "precision": _rate(c["true_positive"], reported),
            "false_negative_rate": _rate(c["missed"], actual),
        }

    finding_ids = Counter(e["finding_id"] for e in events)
    duplicate_events = sum(n - 1 for n in finding_ids.values() if n > 1)
    resolved = [e["cycle"] for e in events if e["disposition"] == "fixed"]
    history = review_history or {}
    return {
        "labeled_findings": len(events),
        "true_positives": truth["true_positive"],
        "false_positives": truth["false_positive"],
        "missed": truth["missed"],
        "precision": _rate(truth["true_positive"],
                           truth["true_positive"] + truth["false_positive"]),
        "false_negative_rate": _rate(truth["missed"],
                                     truth["missed"] + truth["true_positive"]),
        "duplicate_reports": duplicate_events,
        "duplicate_report_rate": _rate(duplicate_events, len(events)),
        "avg_cycles_to_fix": (round(sum(resolved) / len(resolved), 2)
                              if resolved else None),
        "review_cycles": history.get("total_cycles"),
        "dispositions": {k: dispositions[k] for k in VALID_DISPOSITION},
        "by_layer": by_layer,
        "note": "比例仅在有人工标签时计算；无标签返回 null，不默认视为 0",
    }


def format_reviewer_quality(metrics: dict) -> str:
    if not metrics or not metrics.get("labeled_findings"):
        return "Reviewer 质量: 尚无人工标签，误报率/漏报率不可计算"
    p = metrics["precision"]
    f = metrics["false_negative_rate"]
    d = metrics["duplicate_report_rate"]
    return ("Reviewer 质量: "
            f"精确率 {p if p is not None else '—'} ｜ "
            f"漏报率 {f if f is not None else '—'} ｜ "
            f"重复报告率 {d if d is not None else '—'} ｜ "
            f"平均修复轮次 {metrics['avg_cycles_to_fix'] if metrics['avg_cycles_to_fix'] is not None else '—'}")


__all__ = [
    "VALID_TRUTH", "VALID_DISPOSITION", "VALID_LAYERS",
    "validate_feedback", "load_review_feedback", "reviewer_quality",
    "format_reviewer_quality",
]
