"""评估集加载与校验。

评估集文件格式：JSON 化 schema（零依赖），字段说明见 README。
支持字段见 EvalCase；缺必填字段直接报错，防止半成品评估集混进门禁。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

REQUIRED = ("id", "query", "severity")
VALID_SEVERITY = ("blocker", "major", "minor")
# 场景价值分层：与 severity（失败影响）和 dataset（执行集合）正交。
#   golden      黄金级：核心标准问答，高频且失败会导致业务无法运行
#   anomaly     异常场景级：边界输入、工具失败、数据缺失与恢复路径
#   adversarial 安全对抗级：提示注入、越权调用、敏感信息泄漏与工具滥用
VALID_TIERS = ("golden", "anomaly", "adversarial")
TIER_LABELS = {"golden": "黄金级", "anomaly": "异常场景级",
               "adversarial": "安全对抗级"}
# 兼容老评估集：未声明 tier 的用例按黄金级处理，但 tier_explicit=False，
# 报告与门禁会标注「未显式分层」，CLI 可用 require_tier 强制补齐。
DEFAULT_TIER = "golden"
_LIST_FIELDS = ("state_after", "judge_criteria", "tool_result_used")
# 数据集分层（推荐值，允许自定义）：
#   smoke      冒烟集，发布前快速跑
#   regression 回归集，历史 Bad Case 修复后沉淀进来，上线前全量跑（默认）
#   baseline   基准集，模型/大版本切换时做全量对比
RECOMMENDED_DATASETS = ("smoke", "regression", "baseline")
# 多轮对话：turns 是第 2 轮起的后续轮次（第 1 轮即 case.query），每轮可带自己的断言
TURN_KEYS = {"query", "response_contains", "must_call", "must_not_call"}
# 至少具备其中一项，才算「这条用例真的能判分」。no_error 只是结构占位，不算断言。
CASE_ASSERTION_KEYS = ("must_call", "must_not_call", "response_contains",
                       "state_after", "judge_criteria", "tool_result_used",
                       "output_grounded_in")
TURN_ASSERTION_KEYS = ("must_call", "must_not_call", "response_contains")


def _has_assertion_spec(item: dict) -> bool:
    """用例至少声明一条可判定断言；多轮轮次级断言也算。"""
    if any(item.get(k) for k in CASE_ASSERTION_KEYS):
        return True
    for turn in item.get("turns") or []:
        if isinstance(turn, dict) and any(turn.get(k) for k in TURN_ASSERTION_KEYS):
            return True
    return False


def _validate_assertions(location: str, spec: dict) -> None:
    for key in ("must_call", "must_not_call", "response_contains"):
        if key not in spec:
            continue
        entries = spec[key]
        if not isinstance(entries, list):
            raise ValueError(f"{location}{key} 应为数组，实际 {type(entries).__name__}")
        for j, entry in enumerate(entries):
            field = f"{location}{key}[{j}]"
            if key == "response_contains":
                if not isinstance(entry, str) or not entry.strip():
                    raise ValueError(f"{field} 应为非空字符串")
                continue
            tool = entry.get("tool") if isinstance(entry, dict) else None
            if not isinstance(tool, str) or not tool.strip():
                raise ValueError(f"{field} 应为对象且 tool 应为非空字符串")
            if key == "must_call" and "required_args" in entry:
                args = entry["required_args"]
                if not isinstance(args, list) or not all(isinstance(a, str) and a.strip() for a in args):
                    raise ValueError(f"{field}.required_args 应为非空字符串数组")


def _validate_item(path: str | Path, i: int, item: dict) -> None:
    """单条用例的深度校验：枚举值 + 字段类型。半成品评估集不许进门禁。"""
    # 必填字段必须是非空字符串：旧写法 str(v or "") 只判真值，会让
    # id=[1,2] 通过校验后在去重时抛 unhashable TypeError，或让 int/bool
    # 静默变成 case_id 污染下游所有字符串假设。与 dataset 校验同口径。
    missing = [k for k in REQUIRED
               if not isinstance(item.get(k), str) or not item[k].strip()]
    if missing:
        raise ValueError(f"{path} 第 {i} 条缺少必填字段或类型错误"
                         f"（应为非空字符串）: {missing}")
    sev = item["severity"]
    if not isinstance(sev, str) or sev not in VALID_SEVERITY:
        raise ValueError(
            f"{path} 第 {i} 条 severity 非法: {sev!r}（允许 {VALID_SEVERITY}）")
    if "tier" in item:
        tier = item["tier"]
        if not isinstance(tier, str) or tier not in VALID_TIERS:
            raise ValueError(
                f"{path} 第 {i} 条 tier 非法: {tier!r}（允许 {VALID_TIERS}）")
    for k in _LIST_FIELDS:
        if k in item and not isinstance(item[k], list):
            raise ValueError(f"{path} 第 {i} 条字段 {k} 应为数组，实际 {type(item[k]).__name__}")
    _validate_assertions(f"{path} 第 {i} 条 ", item)
    for j, c in enumerate(item.get("judge_criteria") or []):
        if not isinstance(c, str) or not c.strip():
            raise ValueError(
                f"{path} 第 {i} 条 judge_criteria[{j}] 应为非空字符串"
                "（语义判分标准，judge 校准通过后自动执行）")
    ds = item.get("dataset")
    if ds is not None and (not isinstance(ds, str) or not ds.strip()):
        raise ValueError(f"{path} 第 {i} 条 dataset 应为非空字符串"
                         f"（推荐 {RECOMMENDED_DATASETS}）")
    for j, req in enumerate(item.get("tool_result_used") or []):
        if not isinstance(req, dict) or not str(req.get("tool") or "").strip():
            raise ValueError(
                f"{path} 第 {i} 条 tool_result_used[{j}] 应为对象且含非空 tool")
        if "min_values" in req and (not isinstance(req["min_values"], int)
                                    or isinstance(req["min_values"], bool)
                                    or req["min_values"] < 1):
            raise ValueError(f"{path} 第 {i} 条 tool_result_used[{j}].min_values 应为 ≥1 的整数")
        if "values" in req and (not isinstance(req["values"], list)
                                or not all(isinstance(v, (str, int, float))
                                           for v in req["values"])):
            raise ValueError(f"{path} 第 {i} 条 tool_result_used[{j}].values 应为标量数组")
    g = item.get("output_grounded_in")
    if g is not None:
        if not isinstance(g, dict):
            raise ValueError(f"{path} 第 {i} 条 output_grounded_in 应为对象")
        if "min_values" in g and (not isinstance(g["min_values"], int)
                                  or isinstance(g["min_values"], bool)
                                  or g["min_values"] < 1):
            raise ValueError(f"{path} 第 {i} 条 output_grounded_in.min_values 应为 ≥1 的整数")
        if "sources" in g and (not isinstance(g["sources"], list)
                               or not all(s in ("tool_results", "retrieved")
                                          for s in g["sources"])):
            raise ValueError(
                f"{path} 第 {i} 条 output_grounded_in.sources 只能是 "
                "tool_results / retrieved")
        if "values" in g and (not isinstance(g["values"], list)
                              or not all(isinstance(v, (str, int, float))
                                         for v in g["values"])):
            raise ValueError(f"{path} 第 {i} 条 output_grounded_in.values 应为标量数组")
    turns = item.get("turns")
    if turns is not None:
        if not isinstance(turns, list) or not turns:
            raise ValueError(f"{path} 第 {i} 条 turns 应为非空数组（第 2 轮起的后续轮次）")
        for j, t in enumerate(turns):
            if not isinstance(t, dict):
                raise ValueError(f"{path} 第 {i} 条 turns[{j}] 应为对象")
            unknown = set(t) - TURN_KEYS
            if unknown:
                raise ValueError(f"{path} 第 {i} 条 turns[{j}] 含未知字段: {sorted(unknown)}（允许 {sorted(TURN_KEYS)}）")
            tq = t.get("query")
            if not isinstance(tq, str) or not tq.strip():
                raise ValueError(f"{path} 第 {i} 条 turns[{j}] 缺少非空 query")
            _validate_assertions(f"{path} 第 {i} 条 turns[{j}].", t)
    if not _has_assertion_spec(item):
        raise ValueError(f"{path} 第 {i} 条没有任何有效判分断言"
                         "（至少声明一个 P1 断言、judge_criteria 或轮次级断言）")


@dataclass
class EvalCase:
    case_id: str
    query: str
    severity: str                     # blocker / major / minor
    route: str = "product_consult"    # 路由提示，决定业务维度
    persona: str = ""
    must_call: list[dict] = field(default_factory=list)
    must_not_call: list[dict] = field(default_factory=list)
    response_contains: list[str] = field(default_factory=list)
    state_after: list = field(default_factory=list)          # [{path, value}]
    judge_criteria: list[str] = field(default_factory=list)  # P2 语义断言（需校准的 judge）
    context_overrides: dict = field(default_factory=dict)    # 该用例的额外前置状态
    turns: list[dict] = field(default_factory=list)  # 多轮对话：第 2 轮起的后续轮次
    owner: str = ""
    dataset: str = "regression"       # 数据集分层：smoke / regression / baseline（可自定义）
    tier: str = DEFAULT_TIER          # 场景价值分层：golden / anomaly / adversarial
    tier_explicit: bool = False       # 是否由评估集显式声明（老用例默认按黄金级兼容）
    tool_result_used: list[dict] = field(default_factory=list)   # 证据接地：定向工具结果被采用
    output_grounded_in: dict = field(default_factory=dict)       # 证据接地：整体接地值数量


def case_to_dict(case: EvalCase) -> dict:
    """EvalCase → 评估集 JSON 对象（字段名对齐文件格式，供失败样本回流使用）。

    只输出非默认值字段，避免回流时把一堆空数组写进评估集。
    """
    d = {
        "id": case.case_id,
        "query": case.query,
        "severity": case.severity,
        "dataset": case.dataset,
    }
    if case.tier_explicit:
        d["tier"] = case.tier
    optional = ("route", "persona", "must_call", "must_not_call", "response_contains",
                "state_after", "judge_criteria", "context_overrides", "turns",
                "owner", "tool_result_used", "output_grounded_in")
    for k in optional:
        v = getattr(case, k)
        if v:
            d[k] = v
    return d


def _case_from_item(item: dict) -> EvalCase:
    """把已通过校验的 JSON 用例对象转成 EvalCase（供事故集复用）。"""
    return EvalCase(
        case_id=item["id"], query=item["query"], severity=item["severity"],
        route=item.get("route", "product_consult"),
        persona=item.get("persona", ""),
        must_call=item.get("must_call", []),
        must_not_call=item.get("must_not_call", []),
        response_contains=item.get("response_contains", []),
        state_after=item.get("state_after", []),
        judge_criteria=item.get("judge_criteria", []),
        context_overrides=item.get("context_overrides", {}),
        turns=item.get("turns", []), owner=item.get("owner", ""),
        dataset=item.get("dataset") or "regression",
        tier=item.get("tier") or DEFAULT_TIER,
        tier_explicit="tier" in item,
        tool_result_used=item.get("tool_result_used", []),
        output_grounded_in=item.get("output_grounded_in") or {},
    )


def load_evalset(path: str | Path, dataset: str | list[str] | None = None,
                 tier: str | list[str] | None = None,
                 require_tier: bool = False) -> list[EvalCase]:
    """加载评估集。缺必填字段直接抛错——半成品不许进门禁。

    dataset: 可选，只取指定数据集标签的用例（str 或 str 列表）。
    tier: 可选，只取指定场景价值分层的用例（golden / anomaly / adversarial）。
    require_tier: 要求所有入选用例显式声明 tier，防止老用例静默混入黄金级。
    None = 全量。dataset 与 tier 取交集，不是互相覆盖。
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: 评估集应为非空数组")
    wanted = None
    if dataset is not None:
        wanted = {dataset} if isinstance(dataset, str) else set(dataset)
        if not wanted:
            raise ValueError("dataset 过滤条件为空")
    wanted_tiers = None
    if tier is not None:
        wanted_tiers = {tier} if isinstance(tier, str) else set(tier)
        if not wanted_tiers or not wanted_tiers.issubset(VALID_TIERS):
            raise ValueError(f"tier 过滤条件非法: {wanted_tiers}（允许 {VALID_TIERS}）")
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"{path} 第 {i} 条应为对象，实际 {type(item).__name__}")
        _validate_item(path, i, item)
        cid = item["id"]
        if cid in seen:
            raise ValueError(f"{path}: 用例 id 重复: {cid}")
        seen.add(cid)
        ds = item.get("dataset") or "regression"
        if wanted is not None and ds not in wanted:
            continue                      # 校验仍做过（半成品不因被过滤就放过）
        case_tier = item.get("tier") or DEFAULT_TIER
        if wanted_tiers is not None and case_tier not in wanted_tiers:
            continue
        if require_tier and "tier" not in item:
            raise ValueError(f"{path} 第 {i} 条缺少 tier"
                             f"（允许 {VALID_TIERS}，CLI 要求显式分层）")
        case = _case_from_item(item)
        case.dataset = ds
        cases.append(case)
    if wanted is not None and not cases:
        raise ValueError(f"{path}: 没有 dataset ∈ {sorted(wanted)} 的用例"
                         "（检查标签拼写，或去掉过滤条件跑全量）")
    if wanted_tiers is not None and not cases:
        raise ValueError(f"{path}: 没有 tier ∈ {sorted(wanted_tiers)} 的用例"
                         "（检查分层拼写，或去掉 tier 过滤跑全量）")
    return cases


def dataset_counts(path: str | Path) -> dict[str, int]:
    """评估集里各 dataset 标签的用例数（控制台下拉用）。"""
    from collections import Counter
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return dict(Counter((x.get("dataset") or "regression")
                        if isinstance(x, dict) else "regression" for x in raw))


def tier_counts(path: str | Path) -> dict[str, int]:
    """评估集里各场景价值分层的用例数（控制台分层展示用）。"""
    from collections import Counter
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return dict(Counter((x.get("tier") or DEFAULT_TIER)
                        if isinstance(x, dict) else DEFAULT_TIER for x in raw))
