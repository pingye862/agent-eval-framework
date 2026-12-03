"""Reviewer 质量指标：既看漏判，也看噪声、重复报告和收敛成本。

人工反馈文件是一个 JSON 数组，每条代表一个 finding 的人工核验结果：
    {
      "case_id": "C-001",
      "finding_id": "F-001",
      "cycle": 1,
      "ground_truth": "true_positive",  # true_positive / false_positive / missed
      "disposition": "fixed",           # fixed / rejected / intentional / not_important
      "layer": "component",
      "fingerprint": "0123abcd...",     # 可选：finding 指纹，须与报告一致（16 位 hex）
      "note": "可选"
    }

漏报率（false_negative_rate）的口径红线：
- reviewer 的漏报只能通过「对未标记样本做随机抽样的全量核查」发现，
  仅凭 finding 标签是算不出来的（没人报告 ≠ 没有）。
- 因此反馈数组里必须另附审计记录：
    {"type": "audit", "audited": 120, "missed_found": 3, "coverage": 1.0}
- 未核查（无审计记录）→ 漏报率返回 None，并附覆盖率 / 样本量（为 None/0）；
  coverage < 1.0（抽样未全量核查）→ 同样返回 None，只附覆盖率与样本量。

重复报告：仅「同 cycle 内同 (case_id, finding_id)」算重复；
跨 cycle 对同一 finding 的复核是正当流程，不算重复。

avg_cycles_to_fix = fix_cycle - first_seen_cycle（按 (case_id, finding_id) 分组，
first_seen 取同 finding 的最小 cycle，fix 取 disposition=fixed 的最小 cycle）。
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

VALID_TRUTH = ("true_positive", "false_positive", "missed")
VALID_DISPOSITION = ("fixed", "rejected", "intentional", "not_important")
VALID_LAYERS = ("system", "trajectory", "component")
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{16}$")


def _validate_int(raw, key: str, i: int, allow_zero: bool = True) -> int:
    v = raw.get(key)
    if isinstance(v, bool) or not isinstance(v, int) or v < 0 or \
            (v == 0 and not allow_zero):
        raise ValueError(f"audit 记录第 {i} 条 {key} 应为"
                         + (" ≥0 " if allow_zero else " >0 ") + "的整数"
                         f"（实际 {v!r}）")
    return v


def _validate_audit(raw: dict, i: int) -> dict:
    """审计记录：漏报率的唯一合法数据来源。"""
    audited = _validate_int(raw, "audited", i)
    missed = _validate_int(raw, "missed_found", i)
    if missed > audited:
        raise ValueError(f"audit 记录第 {i} 条 missed_found 不能大于 audited")
    coverage = raw.get("coverage")
    if coverage is not None:
        if isinstance(coverage, bool) or not isinstance(coverage, (int, float)) \
                or not 0.0 <= float(coverage) <= 1.0:
            raise ValueError(f"audit 记录第 {i} 条 coverage 应在 0~1 之间"
                             f"（实际 {coverage!r}）")
        coverage = round(float(coverage), 4)
    layer = str(raw.get("layer") or "").strip()
    if layer and layer not in VALID_LAYERS:
        raise ValueError(f"audit 记录第 {i} 条 layer 非法: {layer!r}")
    return {"type": "audit", "audited": audited, "missed_found": missed,
            "coverage": coverage, "layer": layer,
            "note": str(raw.get("note") or "")}


def validate_feedback(events: list[dict]) -> list[dict]:
    if not isinstance(events, list):
        raise ValueError("reviewer 反馈应为数组")
    out = []
    seen_fingerprints: dict[tuple[str, str], set[str]] = defaultdict(set)
    for i, raw in enumerate(events):
        if not isinstance(raw, dict):
            raise ValueError(f"reviewer 反馈第 {i} 条应为对象")
        if str(raw.get("type") or "").strip() == "audit" or "audited" in raw:
            out.append(_validate_audit(raw, i))
            continue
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
        # finding_id 与 fingerprint 的一致性校验：
        # - fingerprint 若提供，必须是 convergence 指纹格式（16 位小写 hex）
        # - 同一 (case_id, finding_id) 的 fingerprint 不允许自相矛盾
        fingerprint = str(raw.get("fingerprint") or "").strip().lower()
        if fingerprint and not _FINGERPRINT_RE.match(fingerprint):
            raise ValueError(f"reviewer 反馈第 {i} 条 fingerprint 非法: "
                             f"{raw.get('fingerprint')!r}（应为 16 位 hex 指纹，"
                             "与 convergence.finding_fingerprint 一致）")
        seen_fingerprints[(case_id, finding_id)].add(fingerprint)
        out.append({
            "case_id": case_id, "finding_id": finding_id, "cycle": cycle,
            "ground_truth": truth, "disposition": disposition,
            "layer": layer, "fingerprint": fingerprint,
            "note": str(raw.get("note") or ""),
        })
    for (case_id, finding_id), fps in seen_fingerprints.items():
        non_empty = {f for f in fps if f}
        if len(non_empty) > 1:
            raise ValueError(
                f"finding ({case_id}, {finding_id}) 的 fingerprint 不一致: "
                f"{sorted(non_empty)} —— 同一 finding 的指纹必须唯一")
    return out


def load_review_feedback(path: str | Path) -> list[dict]:
    return validate_feedback(json.loads(Path(path).read_text(encoding="utf-8")))


def _rate(num: int, den: int):
    return round(num / den, 4) if den else None


def _aggregate_audits(audits: list[dict], layer: str = "") -> dict:
    """聚合审计记录；layer 过滤后取该层的审计（无则回空）。"""
    picked = [a for a in audits if not layer or a["layer"] == layer] \
        if layer else audits
    audited = sum(a["audited"] for a in picked)
    missed = sum(a["missed_found"] for a in picked)
    coverages = [a["coverage"] for a in picked if a["coverage"] is not None]
    coverage = min(coverages) if coverages else None
    return {"audited": audited, "missed_found": missed, "coverage": coverage}


def reviewer_quality(events: list[dict], review_history: dict | None = None) -> dict:
    """计算 reviewer 质量。未提供人工标签时只返回计数与 None。

    漏报率只在「随机抽样全量核查」（audit 记录，coverage 达 1.0）后计算；
    未核查返回 None，并附 audit_coverage / audit_sample_size。
    """
    events = validate_feedback(events)
    findings = [e for e in events if e.get("type") != "audit"]
    audits = [e for e in events if e.get("type") == "audit"]
    truth = Counter(e["ground_truth"] for e in findings)
    dispositions = Counter(e["disposition"] for e in findings)

    audit_overall = _aggregate_audits(audits)

    def _fn_rate(audited: int, missed: int, coverage) -> float | None:
        # 只有全量核查（coverage 明示或默认视为 1.0）后的漏报数才能外推；
        # 抽样未核查完的比例不能代表整体漏报率，宁可返回 None。
        full = coverage is None or coverage >= 1.0
        return _rate(missed, audited) if (full and audited) else None

    by_layer = {}
    for layer in VALID_LAYERS:
        subset = [e for e in findings if e["layer"] == layer]
        if not subset:
            continue
        layer_audit = _aggregate_audits(audits, layer=layer)
        c = Counter(e["ground_truth"] for e in subset)
        reported = c["true_positive"] + c["false_positive"]
        actual = c["true_positive"] + c["missed"]
        layer_fn = _fn_rate(layer_audit["audited"], layer_audit["missed_found"],
                            layer_audit["coverage"]) \
            if layer_audit["audited"] else None
        by_layer[layer] = {
            "labeled": len(subset),
            "precision": _rate(c["true_positive"], reported),
            # 层级漏报率同样只认全量核查；无该层审计 → None
            "false_negative_rate": layer_fn,
        }

    # 重复报告：仅同 cycle 内同 (case_id, finding_id) 算重复；
    # 跨 cycle 复核同一 finding 是正当流程。
    same_cycle = Counter((e["case_id"], e["finding_id"], e["cycle"])
                         for e in findings)
    duplicate_events = sum(n - 1 for n in same_cycle.values() if n > 1)

    # avg_cycles_to_fix = fix_cycle - first_seen_cycle
    by_finding: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for e in findings:
        by_finding[(e["case_id"], e["finding_id"])].append(e)
    cycles_to_fix = []
    for events_of in by_finding.values():
        first_seen = min(e["cycle"] for e in events_of)
        fix_cycles = [e["cycle"] for e in events_of
                      if e["disposition"] == "fixed"]
        if fix_cycles:
            cycles_to_fix.append(min(fix_cycles) - first_seen)
    avg_cycles = (round(sum(cycles_to_fix) / len(cycles_to_fix), 2)
                  if cycles_to_fix else None)

    history = review_history or {}
    return {
        "labeled_findings": len(findings),
        "true_positives": truth["true_positive"],
        "false_positives": truth["false_positive"],
        "missed": truth["missed"],
        "precision": _rate(truth["true_positive"],
                           truth["true_positive"] + truth["false_positive"]),
        "false_negative_rate": _fn_rate(audit_overall["audited"],
                                        audit_overall["missed_found"],
                                        audit_overall["coverage"]),
        "audit_coverage": audit_overall["coverage"],
        "audit_sample_size": audit_overall["audited"],
        "audit_missed_found": (audit_overall["missed_found"]
                               if audit_overall["audited"] else None),
        "duplicate_reports": duplicate_events,
        "duplicate_report_rate": _rate(duplicate_events, len(findings)),
        "avg_cycles_to_fix": avg_cycles,
        "review_cycles": history.get("total_cycles"),
        "dispositions": {k: dispositions[k] for k in VALID_DISPOSITION},
        "by_layer": by_layer,
        "note": "漏报率仅在对未标记样本随机抽样全量核查（audit 记录）后计算，"
                "未核查返回 null 并附覆盖率/样本量；重复报告仅计同 cycle "
                "同 (case_id, finding_id)；其余比例仅在有人工标签时计算",
    }


def format_reviewer_quality(metrics: dict) -> str:
    if not metrics or not metrics.get("labeled_findings"):
        return "Reviewer 质量: 尚无人工标签，误报率/漏报率不可计算"
    p = metrics["precision"]
    f = metrics["false_negative_rate"]
    d = metrics["duplicate_report_rate"]
    fn_text = "—"
    if f is None:
        cov = metrics.get("audit_coverage")
        size = metrics.get("audit_sample_size") or 0
        fn_text = (f"—（漏报未经全量核查: 覆盖率 {cov if cov is not None else '—'}"
                   f"/样本 {size}）")
    else:
        fn_text = str(f)
    return ("Reviewer 质量: "
            f"精确率 {p if p is not None else '—'} ｜ "
            f"漏报率 {fn_text} ｜ "
            f"重复报告率 {d if d is not None else '—'} ｜ "
            f"平均修复轮次 {metrics['avg_cycles_to_fix'] if metrics['avg_cycles_to_fix'] is not None else '—'}")


__all__ = [
    "VALID_TRUTH", "VALID_DISPOSITION", "VALID_LAYERS",
    "validate_feedback", "load_review_feedback", "reviewer_quality",
    "format_reviewer_quality",
]
