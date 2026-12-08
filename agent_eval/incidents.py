"""独立事故回归集：把线上事故变成每次改动都必须回放的评测输入。

与失败样本回灌不同，事故集不依赖某一轮跑批是否失败，也不把实际输出当标准答案。
每条事故必须由人确认根因、漏检层和期望检查层，再沉淀为可执行用例。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from evalset import VALID_TIERS, EvalCase, _validate_item, case_to_dict
from models import AttributionLayer

VALID_SOURCES = ("online", "user_feedback", "human_review", "incident_review")
VALID_LAYERS = tuple(x.value for x in AttributionLayer)
VALID_LEVELS = ("L0", "L1", "L2")


@dataclass
class Incident:
    incident_id: str
    case: EvalCase
    source: str = "incident_review"
    missed_by: list[str] = field(default_factory=list)
    root_cause: str = ""
    expected_layer: str = ""
    expected_tier: str = ""
    fixed_at: str = ""
    note: str = ""
    level: str = "L0"

    def to_dict(self) -> dict:
        return {
            "incident_id": self.incident_id,
            "source": self.source,
            "missed_by": list(self.missed_by),
            "root_cause": self.root_cause,
            "expected_layer": self.expected_layer,
            "expected_tier": self.expected_tier,
            "fixed_at": self.fixed_at,
            "note": self.note,
            "level": self.level,
            "case": case_to_dict(self.case),
        }


def _require_text(obj: dict, key: str, where: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} 缺少非空字符串字段 {key}")
    return value.strip()


def validate_incident(raw: dict, index: int = 0) -> Incident:
    where = f"事故集第 {index} 条"
    if not isinstance(raw, dict):
        raise ValueError(f"{where} 应为对象")
    incident_id = _require_text(raw, "incident_id", where)
    source = raw.get("source", "incident_review")
    if source not in VALID_SOURCES:
        raise ValueError(f"{where} source 非法: {source!r}（允许 {VALID_SOURCES}）")
    missed_by = raw.get("missed_by", [])
    if not isinstance(missed_by, list) or not all(isinstance(x, str) and x.strip() for x in missed_by):
        raise ValueError(f"{where} missed_by 应为非空字符串数组")
    expected_layer = raw.get("expected_layer", "")
    if expected_layer and expected_layer not in VALID_LAYERS:
        raise ValueError(f"{where} expected_layer 非法: {expected_layer!r}（允许 {VALID_LAYERS}）")
    level = str(raw.get("level") or "L0").upper()
    if level not in VALID_LEVELS:
        raise ValueError(f"{where} level 非法: {level!r}（允许 {VALID_LEVELS}）")
    root_cause = _require_text(raw, "root_cause", where)
    case_raw = raw.get("case")
    if not isinstance(case_raw, dict):
        raise ValueError(f"{where} case 应为对象")
    _validate_item(f"{where} case", 0, case_raw)
    # 直接复用评估集加载器的字段构造逻辑，避免两套 schema 漂移。
    from evalset import _case_from_item
    case = _case_from_item(case_raw)
    case.dataset = "incident"
    expected_tier = str(raw.get("expected_tier") or case.tier or "").strip()
    if expected_tier and expected_tier not in VALID_TIERS:
        raise ValueError(f"{where} expected_tier 非法: {expected_tier!r}"
                         f"（允许 {VALID_TIERS}）")
    return Incident(
        incident_id=incident_id, case=case, source=source,
        missed_by=[x.strip() for x in missed_by], root_cause=root_cause,
        expected_layer=expected_layer, expected_tier=expected_tier,
        fixed_at=str(raw.get("fixed_at") or "").strip(),
        note=str(raw.get("note") or "").strip(), level=level,
    )


def load_incidents(path: str | Path) -> list[Incident]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: 事故集应为非空数组")
    incidents = [validate_incident(x, i) for i, x in enumerate(raw)]
    ids = [x.incident_id for x in incidents]
    case_ids = [x.case.case_id for x in incidents]
    if len(ids) != len(set(ids)):
        raise ValueError("incident_id 不允许重复")
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("事故集中的 case.id 不允许重复，否则无法映射回放结果")
    return incidents


def save_incidents(path: str | Path, incidents: list[Incident]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([x.to_dict() for x in incidents], ensure_ascii=False, indent=2),
                 encoding="utf-8")


def export_incident_evalset(path: str | Path, incidents: list[Incident]) -> int:
    """导出为普通回归评估集，便于接入现有 CI；默认另存，不覆盖原文件。"""
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"拒绝覆盖已有文件: {p}；如需更新请换一个路径")
    rows = []
    for incident in incidents:
        row = case_to_dict(incident.case)
        row["dataset"] = "regression"
        row["owner"] = row.get("owner") or incident.incident_id
        rows.append(row)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(rows)


def replay_incidents(path: str | Path, runner, level: str | None = None,
                     context: dict | None = None, repeat: int = 1) -> dict:
    """回放事故并生成可阻断门禁的结论。

    除 case_status 外，还校验 expected_layer/missed_by 是否真的被本次有效断言覆盖，
    避免一条无关关键词断言把历史事故「碰巧跑绿」。
    """
    if level is not None and str(level).upper() not in VALID_LEVELS:
        raise ValueError(f"回放 level 非法: {level!r}（允许 {VALID_LEVELS}）")
    incidents = load_incidents(path)
    groups: dict[str, list[Incident]] = {}
    for incident in incidents:
        effective_level = str(level or incident.level).upper()
        groups.setdefault(effective_level, []).append(incident)

    from harness import EvalReport  # 延迟导入，避免 import 环
    reports: list[EvalReport] = []
    outcomes = []
    for lv, group in groups.items():
        rep = runner.run_all([x.case for x in group], level=lv,
                             context=context, repeat=repeat)
        reports.append(rep)
        outcomes.extend(rep.outcomes)
    first = reports[0]
    combined = EvalReport(
        level=",".join(sorted(groups)), outcomes=outcomes, repeat=repeat,
        run_id=first.run_id, env=first.env, dataset=first.dataset, ts=first.ts,
    )
    by_case = {o.case.case_id: o for o in outcomes}
    rows, gate_reasons = [], []
    for incident in incidents:
        outcome = by_case[incident.case.case_id]
        effective = outcome.effective
        layers = {a.layer.value for a in effective}
        kinds = {a.kind for a in outcome.declared}
        checked = layers | kinds
        expected_layer_ok = (
            not incident.expected_layer
            or incident.expected_layer in layers
            or (outcome.case_status == "failed"
                and outcome.attribution == incident.expected_layer)
        )
        missed_by_checked = all(x in checked for x in incident.missed_by)
        reasons = []
        if outcome.case_status == "failed":
            reasons.append("事故回放失败")
        elif outcome.case_status == "undetermined":
            reasons.append("事故回放未有效测试")
        if not expected_layer_ok:
            reasons.append(f"期望层 {incident.expected_layer} 未被有效断言覆盖")
        expected_tier_ok = (not incident.expected_tier
                            or incident.expected_tier == outcome.case.tier)
        if not expected_tier_ok:
            reasons.append(f"期望分层 {incident.expected_tier} 与实际 "
                           f"{outcome.case.tier} 不一致")
        if not missed_by_checked:
            reasons.append("漏检来源 " + ", ".join(incident.missed_by) + " 未被本次断言覆盖")
        if outcome.review_required:
            reasons.append("存在待人工审核信号")
        regression_ok = (outcome.case_status == "passed" and expected_layer_ok
                         and expected_tier_ok and missed_by_checked
                         and not outcome.review_required)
        for reason in reasons:
            gate_reasons.append(f"{incident.incident_id}: {reason}")
        rows.append({
            "incident_id": incident.incident_id,
            "case_id": incident.case.case_id,
            "source": incident.source,
            "root_cause": incident.root_cause,
            "expected_layer": incident.expected_layer,
            "expected_layer_ok": expected_layer_ok,
            "expected_tier": incident.expected_tier,
            "expected_tier_ok": expected_tier_ok,
            "tier": outcome.case.tier,
            "missed_by": incident.missed_by,
            "missed_by_checked": missed_by_checked,
            "fixed_at": incident.fixed_at,
            "level": str(level or incident.level).upper(),
            "case_status": outcome.case_status,
            "passed": regression_ok,
            "regression_ok": regression_ok,
            "review_required": outcome.review_required,
            "first_error": outcome.first_error.target if outcome.first_error else None,
            "attribution": outcome.attribution,
            "checked_layers": sorted(layers),
            "checked_kinds": sorted(kinds),
        })
    passed = sum(1 for x in rows if x["regression_ok"])
    return {
        "run_id": combined.run_id,
        "total": len(rows),
        "passed": passed,
        "failed": sum(1 for x in rows if x["case_status"] == "failed"),
        "undetermined": sum(1 for x in rows if x["case_status"] == "undetermined"),
        "invalid": sum(1 for x in rows if x["case_status"] == "passed" and not x["regression_ok"]),
        "success_rate": passed / len(rows) if rows else 0.0,
        "levels": sorted(groups),
        "gate_ok": not gate_reasons,
        "gate_reasons": gate_reasons,
        "incidents": rows,
        "report": combined,
    }


__all__ = [
    "Incident", "VALID_SOURCES", "VALID_LAYERS", "validate_incident",
    "load_incidents", "save_incidents", "export_incident_evalset",
    "replay_incidents",
]
