"""审查收敛：限制循环、抑制重复 finding、支持仅看变化项。

这里的「审查」指对同一批评测结论的复核，不改变 Agent 的 repeat 复跑语义。
核心规则：
- 同一 finding 在内容（含 status / layer / run_id）未变化时只报告一次；
  指纹绑定 status：failed → need_review 属于状态变化，必须重新进入队列；
- seen 按轮次滚动：finding 修复（本轮不再出现）后从 seen 移除，
  修复后复现一律标 new，不允许被历史 seen 静默吞掉；
- resolved 与三态对齐：只有本轮无 finding 且所有用例三态均为 passed
  才算 resolved；存在 failed / undetermined 用例却收集不到 finding 时
  转根因复核，不许静默放行；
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

# 指纹算法版本：纳入 status/layer/run_id 后升版（v2），
# 旧 v1 指纹（不含状态）与新指纹不可混用比较。
FINGERPRINT_VERSION = "fp-v2"


def _norm_detail(detail: str) -> str:
    """折叠空白与大小写，避免纯格式差异被当成新问题。"""
    return re.sub(r"\s+", " ", str(detail or "").strip()).lower()


def _assertion_fields(assertion) -> tuple[str, str, str, str]:
    """从断言对象 / dict 抽出 (kind, detail, status, layer)。"""
    if isinstance(assertion, dict):
        kind = assertion.get("kind", "")
        detail = assertion.get("detail", "")
        layer = assertion.get("layer", "")
        status = str(assertion.get("status") or (
            "skipped" if assertion.get("skipped") else
            "passed" if assertion.get("ok") else "failed"))
    else:
        kind = getattr(assertion, "kind", "")
        detail = getattr(assertion, "detail", "")
        layer = getattr(getattr(assertion, "layer", None), "value", "")
        status = assertion.result_status()
    return str(kind), str(detail), str(status), str(layer)


def finding_fingerprint(case_id: str, assertion, run_id: str = "") -> str:
    """稳定 finding 指纹（v2）：同用例、同类型、同细节、同状态、同层、
    同 run 才视为同一 finding。

    status / layer / run_id 纳入指纹：
    - failed → need_review 属于状态变化，指纹不同 → 视为 changed；
    - layer 变化意味着归因口径变化，也必须重审；
    - run_id 变化（换一批跑批）时 findings 天然是新一批，不复用旧抑制。
    指纹绑定 FINGERPRINT_VERSION，算法升级后新旧指纹不会意外对齐。
    """
    kind, detail, status, layer = _assertion_fields(assertion)
    raw = json.dumps([FINGERPRINT_VERSION, str(case_id), str(kind),
                      _norm_detail(detail), status, layer, str(run_id or "")],
                     ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _run_id_of(outcome) -> str:
    """从 outcome 里取 run_id（dict 报告带 run_id 时纳入指纹；对象/缺省为空）。"""
    if isinstance(outcome, dict):
        return str(outcome.get("run_id") or "")
    return str(getattr(outcome, "run_id", "") or "")


def _case_status_of(outcome) -> str:
    """读取 outcome 的三态状态（passed / failed / undetermined）。

    - dict：优先 case_status；report 级 dict（含 cases）按内部用例聚合；
          只有 passed 布尔的老格式按 passed/undetermined 兜底
    - 对象：读 case_status 属性（CaseOutcome）
    """
    if isinstance(outcome, dict):
        status = outcome.get("case_status")
        if status in ("passed", "failed", "undetermined"):
            return str(status)
        cases = outcome.get("cases")
        if isinstance(cases, list) and cases:
            statuses = set()
            for c in cases:
                if not isinstance(c, dict):
                    statuses.add("undetermined")
                    continue
                s = c.get("case_status")
                if s not in ("passed", "failed", "undetermined"):
                    s = "passed" if c.get("passed") else "failed"
                statuses.add(s)
            if statuses == {"passed"}:
                return "passed"
            return "failed" if "failed" in statuses else "undetermined"
        return "passed" if outcome.get("passed") else "undetermined"
    return str(getattr(outcome, "case_status", "") or "undetermined")


def _assertions(outcome):
    if isinstance(outcome, dict):
        return outcome.get("assertions") or []
    return getattr(outcome, "assertions", []) or []


def collect_findings(outcome, run_id: str | None = None) -> list[dict]:
    """收集未解决 finding；passed 不进入队列。

    run_id: 显式传入时纳入指纹；None 时自动从 dict outcome 的 run_id 字段
    读取（对象 outcome 无该字段，保持空串的稳定口径）。
    """
    case_id = (outcome.get("case_id") or outcome.get("id") or ""
               if isinstance(outcome, dict)
               else getattr(getattr(outcome, "case", None), "case_id", ""))
    if run_id is None:
        run_id = _run_id_of(outcome)
    out = []
    for a in _assertions(outcome):
        status = _assertion_fields(a)[2]
        if status not in UNRESOLVED:
            continue
        kind, detail, _status, layer = _assertion_fields(a)
        out.append({
            "case_id": case_id,
            "kind": kind,
            "detail": detail,
            "layer": layer,
            "status": status,
            "run_id": str(run_id or ""),
            "fingerprint": finding_fingerprint(case_id, a, run_id=run_id or ""),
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
    """跨报告跟踪 finding。每轮只把新问题送入人工/自动复核。

    seen 按轮次滚动：每轮结束后 seen 就是本轮的指纹集合 ——
    本轮消失（修复）的 finding 下轮复现时一律标 new。
    """

    def __init__(self, policy: ReviewPolicy | None = None) -> None:
        self.policy = policy or ReviewPolicy()
        self.seen: set[str] = set()

    def record(self, outcome, cycle: int | None = None) -> CycleDecision:
        return self.record_many([outcome], cycle=cycle)

    def record_many(self, outcomes, cycle: int | None = None) -> CycleDecision:
        """记录一轮审查（可包含多条用例）。"""
        current = [f for outcome in outcomes
                   for f in collect_findings(outcome)]
        if not hasattr(self, "_cycle"):
            self._cycle = 0
        self._cycle += 1
        cycle = self._cycle
        new, repeated = [], []
        for f in current:
            (repeated if f["fingerprint"] in self.seen else new).append(f)
        # seen 按轮次滚动：本轮仍存在的指纹保留，消失（已修复）的移除 ——
        # 修复后复现的 finding 不会被旧 seen 静默吞成 repeated。
        self.seen = {f["fingerprint"] for f in current}
        if not current:
            # resolved 与三态对齐：只有全部用例三态均为 passed 才算 resolved；
            # 存在 failed / undetermined 却收集不到 finding 的轮次必须转根因复核。
            all_passed = all(_case_status_of(o) == "passed" for o in outcomes)
            if all_passed:
                return CycleDecision(cycle, new, repeated, [], "resolved",
                                     "本轮无未解决 finding")
            return CycleDecision(
                cycle, new, repeated, [], "root_cause_review",
                "无 finding 但存在 failed / undetermined 用例（三态未对齐），"
                "停止局部修补，复核用例与断言覆盖")
        if cycle >= self.policy.max_cycles:
            return CycleDecision(
                cycle, new, repeated, current, "root_cause_review",
                f"已达 {self.policy.max_cycles} 轮上限；停止局部修补，复核用例、Prompt、工具或整体方案")
        return CycleDecision(cycle, new, repeated, current, "continue",
                             f"新增 {len(new)} / 重复 {len(repeated)}")


def _identity_key(f: dict) -> tuple:
    """finding 的内容身份（不含状态）：用于区分「内容没变只是状态变」。

    run_id 不参与身份：跨 run 复核同一内容的问题时，状态变化仍可被识别。
    """
    return (f.get("case_id"), f.get("kind"), _norm_detail(f.get("detail")))


def changed_findings(previous: Iterable[dict], current: Iterable[dict]) -> list[dict]:
    """仅返回相对上一轮「新增或发生变化」的 finding。

    同时比对指纹与状态：
    - 指纹一致 → 未变化；
    - 指纹不同但内容身份相同、状态相同 → 视为未变化（仅 run_id 等版本因素不同）；
    - 指纹不同且状态变化（如 failed → need_review）→ 必须重审；
    - 内容身份不在上一轮 → 新 finding。
    """
    prev_list = list(previous)
    prev_fps = {f.get("fingerprint") for f in prev_list}
    prev_by_identity = {_identity_key(f): f for f in prev_list}
    out = []
    for f in current:
        if f.get("fingerprint") in prev_fps:
            continue
        prev = prev_by_identity.get(_identity_key(f))
        if prev is not None and prev.get("status") == f.get("status"):
            continue    # 内容与状态均未变化，只是 run/层等版本因素差异
        out.append(f)
    return out


def summarize_review_history(outcomes: list, policy: ReviewPolicy | None = None) -> dict:
    """把多轮 outcome/report case 转成可审计的收敛摘要。"""
    tracker = ReviewCycleTracker(policy)
    decisions = []
    for outcome in outcomes:
        if isinstance(outcome, dict) and isinstance(outcome.get("cases"), list):
            cases = outcome["cases"]
            run_id = str(outcome.get("run_id") or "")
            if run_id:
                # report 级 run_id 下沉进各用例（用例未自带 run_id 时），
                # 使指纹把「换一批跑批」视作新 finding，不再复用旧抑制。
                cases = [{**c, "run_id": run_id}
                         if isinstance(c, dict) and not c.get("run_id") else c
                         for c in cases]
            d = tracker.record_many(cases)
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
    "FINGERPRINT_VERSION",
    "finding_fingerprint", "collect_findings", "changed_findings",
    "summarize_review_history",
]
