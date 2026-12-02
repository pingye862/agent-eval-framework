"""审查收敛：限制循环、抑制重复 finding、支持仅看变化项。

这里的「审查」指对同一批评测结论的复核，不改变 Agent 的 repeat 复跑语义。
核心规则：
- 同一 finding 在内容未变化时只报告一次；
- 默认最多 3 轮，超限后要求根因复核，而不是继续局部打补丁；
- 后续轮次可以只检查新增或发生变化的 finding。
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Iterable


UNRESOLVED = ("failed", "need_review", "skipped")


def _norm_detail(detail: str) -> str:
    """折叠空白与大小写，避免纯格式差异被当成新问题。"""
    return re.sub(r"\s+", " ", str(detail or "").strip()).lower()


def finding_fingerprint(case_id: str, assertion) -> str:
    """稳定 finding 指纹：同用例、同类型、同细节视为重复报告。"""
    kind = getattr(assertion, "kind", "") if not isinstance(assertion, dict) else assertion.get("kind", "")
    detail = getattr(assertion, "detail", "") if not isinstance(assertion, dict) else assertion.get("detail", "")
    raw = json.dumps([str(case_id), str(kind), _norm_detail(detail)],
                     ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _assertions(outcome):
    if isinstance(outcome, dict):
        return outcome.get("assertions") or []
    return getattr(outcome, "assertions", []) or []


def _status(assertion) -> str:
    if isinstance(assertion, dict):
        return str(assertion.get("status") or (
            "skipped" if assertion.get("skipped") else
            "passed" if assertion.get("ok") else "failed"))
    return assertion.result_status()


def collect_findings(outcome) -> list[dict]:
    """收集未解决 finding；passed 不进入队列。"""
    case_id = (outcome.get("case_id") or outcome.get("id") or ""
               if isinstance(outcome, dict)
               else getattr(getattr(outcome, "case", None), "case_id", ""))
    out = []
    for a in _assertions(outcome):
        status = _status(a)
        if status not in UNRESOLVED:
            continue
        if isinstance(a, dict):
            kind, detail = a.get("kind", ""), a.get("detail", "")
            layer = a.get("layer", "")
        else:
            kind, detail = a.kind, a.detail
            layer = getattr(getattr(a, "layer", None), "value", "")
        out.append({
            "case_id": case_id,
            "kind": kind,
            "detail": detail,
            "layer": layer,
            "status": status,
            "fingerprint": finding_fingerprint(case_id, a),
        })
    return out


@dataclass(frozen=True)
class ReviewPolicy:
    max_cycles: int = 3

    def __post_init__(self) -> None:
        if self.max_cycles < 1:
            raise ValueError("max_cycles 必须 ≥ 1")


@dataclass
class CycleDecision:
    cycle: int
    new_findings: list[dict] = field(default_factory=list)
    repeated_findings: list[dict] = field(default_factory=list)
    unresolved_findings: list[dict] = field(default_factory=list)
    action: str = "continue"          # resolved / continue / root_cause_review
    reason: str = ""


class ReviewCycleTracker:
    """跨报告跟踪 finding。每轮只把新问题送入人工/自动复核。"""

    def __init__(self, policy: ReviewPolicy | None = None) -> None:
        self.policy = policy or ReviewPolicy()
        self.seen: set[str] = set()

    def record(self, outcome, cycle: int | None = None) -> CycleDecision:
        return self.record_many([outcome], cycle=cycle)

    def record_many(self, outcomes, cycle: int | None = None) -> CycleDecision:
        """记录一轮审查（可包含多条用例）。"""
        current = [f for outcome in outcomes for f in collect_findings(outcome)]
        if not hasattr(self, "_cycle"):
            self._cycle = 0
        self._cycle += 1
        cycle = self._cycle
        new, repeated = [], []
        for f in current:
            (repeated if f["fingerprint"] in self.seen else new).append(f)
        self.seen.update(f["fingerprint"] for f in current)
        if not current:
            return CycleDecision(cycle, new, repeated, [], "resolved", "本轮无未解决 finding")
        if cycle >= self.policy.max_cycles:
            return CycleDecision(
                cycle, new, repeated, current, "root_cause_review",
                f"已达 {self.policy.max_cycles} 轮上限；停止局部修补，复核用例、Prompt、工具或整体方案")
        return CycleDecision(cycle, new, repeated, current, "continue",
                             f"新增 {len(new)} / 重复 {len(repeated)}")


def changed_findings(previous: Iterable[dict], current: Iterable[dict]) -> list[dict]:
    """仅返回相对上一轮新增或内容变化的 finding。"""
    old = {f.get("fingerprint"): f for f in previous}
    return [f for f in current if f.get("fingerprint") not in old]


def summarize_review_history(outcomes: list, policy: ReviewPolicy | None = None) -> dict:
    """把多轮 outcome/report case 转成可审计的收敛摘要。"""
    tracker = ReviewCycleTracker(policy)
    decisions = []
    for outcome in outcomes:
        if isinstance(outcome, dict) and isinstance(outcome.get("cases"), list):
            d = tracker.record_many(outcome["cases"])
        elif isinstance(outcome, list):
            d = tracker.record_many(outcome)
        else:
            d = tracker.record(outcome)
        decisions.append({
            "cycle": d.cycle,
            "new_findings": d.new_findings,
            "repeated_findings": d.repeated_findings,
            "unresolved_count": len(d.unresolved_findings),
            "action": d.action,
            "reason": d.reason,
        })
    return {
        "policy": {"max_cycles": tracker.policy.max_cycles},
        "cycles": decisions,
        "total_cycles": len(decisions),
        "new_findings": sum(len(d["new_findings"]) for d in decisions),
        "repeated_findings": sum(len(d["repeated_findings"]) for d in decisions),
        "final_action": decisions[-1]["action"] if decisions else "not_started",
    }


__all__ = [
    "ReviewPolicy", "CycleDecision", "ReviewCycleTracker",
    "finding_fingerprint", "collect_findings", "changed_findings",
    "summarize_review_history",
]
