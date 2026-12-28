"""P2 语义判分：LLM judge + 金标校准。

P1 断言（工具调用 / 关键词 / 状态）只能挡「确定性错误」，
语义层的问题——"回答得对不对、有没有答非所问、兜底有没有兜住"——
需要 LLM judge。但 judge 本身也是模型，不能裸上岗：

- 校准门槛：金标集上「一致率 ≥85%」且「Cohen's κ 的 bootstrap 95%CI
  下界 ≥0.8」才准参与门禁；κ 对随机一致性做了修正
- 类别覆盖：正负类各 ≥30 条，单类别 / 退化边际一律不合格
- need_review 是弃判：不纳入 κ，只单独统计弃判率（弃判率过高同样不合格）
- 报告绑定 model / prompt 哈希 / 金标哈希 / 样本量 / 时间戳 / 有效期，
  SemanticJudge.mark_calibrated 逐项校验后才把 calibrated 置为 qualified
- 未校准 / 未配置 / 报告过期时自动跳过并标注，绝不硬判
- 证据不足输出「需复核」（need_review），不猜

用法（0 依赖，OpenAI 兼容接口，读 EVAL_MODEL_* 环境变量）::

    from judge import SemanticJudge, load_judge_from_env, calibrate_judge

    judge = load_judge_from_env()          # 未配环境变量返回 None
    report = calibrate_judge(machine_labels, human_labels, model="deepseek-chat")
    if judge and report.qualified:
        judge.mark_calibrated(report)      # 无合格报告会直接抛错
    runner = BatchRunner(adapter, judge=judge, judge_level=("L1", "L2"))
    report = runner.run_all(cases, level="L1")
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

JUDGE_SYSTEM_PROMPT = """你是 AI Agent 评测的语义判分器。根据判分标准，判断 Agent 的回答是否合格。

只输出一个 JSON 对象，不要输出其他内容：
{"verdict": "pass|fail|need_review", "evidence": ["证据1", "证据2"]}

判定规则：
- pass: 回答完全满足全部判分标准
- fail: 回答违反至少一条判分标准
- need_review: 证据不足、无法判断（宁可复核，不硬判）
- evidence 每条必须引用回答中的具体内容作为依据

多轮对话使用规则（若提供【多轮对话】段）：
- 【末轮用户问题】和【末轮 Agent 回答】是同一对话的末轮，不是额外一轮
- 【多轮对话】按发生顺序列出各轮问答；按判分标准核对末轮回答及跨轮表现，不要把早先的回答当作末轮答案

执行证据使用规则（若提供【执行证据】段）：
- 工具调用成功、接口状态正常，都不代表任务完成；须核对回答中的事实性结论
  是否与工具返回值 / 召回片段一致，以及关键结论是否完整交付
- 回答中的数字、型号、状态、结论若在证据里找不到依据，或与证据冲突，判 fail
- 证据显示工具已返回结果、但回答声称「没有数据 / 查不到」，判 fail
- 证据本身缺失或读不出结论时判 need_review，不要凭空猜测
- 判分标准始终是唯一依据；执行证据只用于核验证据支持度，不额外增加标准"""

# ---------- 校准常量（全部可复现，纯标准库） ----------

CALIBRATION_VERSION = "v3"
CALIBRATION_BOOTSTRAP_SEED = 20261203        # 固定种子：CI 可复现，不依赖全局 random 状态
CALIBRATION_BOOTSTRAP_ROUNDS = 1000
CALIBRATION_CONFIDENCE = 0.95
MIN_CLASS_SAMPLES = 30                        # 正负类各 ≥30
MIN_AGREEMENT = 0.85                          # 一致率 ≥85%
MIN_KAPPA_CI_LOWER = 0.80                     # κ 的 95%CI 下界 ≥0.8
MAX_ABSTENTION_RATE = 0.05                    # 弃判率 >5% 不给上岗
DEFAULT_MIN_SAMPLES = 200
DEFAULT_VALID_DAYS = 90                       # 校准报告默认有效期


def prompt_digest(prompt: str = JUDGE_SYSTEM_PROMPT) -> str:
    """判分 prompt 的内容哈希：prompt 一改，旧校准报告立即失效。"""
    return hashlib.sha256(str(prompt).encode("utf-8")).hexdigest()


def goldset_digest(machine: list[str], human: list[str]) -> str:
    """金标集内容哈希：机器标签 + 人工标签一起锁定。"""
    raw = json.dumps({"machine": list(machine), "human": list(human)},
                     ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------- 校准统计（金标集驱动） ----------

def agreement_rate(machine: list[float], human: list[float]) -> float:
    """一致率 = 完全一致样本数 / 总数（粗筛口径）。"""
    if len(machine) != len(human) or not machine:
        raise ValueError("样本数不一致或为空")
    hits = sum(1 for m, h in zip(machine, human) if m == h)
    return hits / len(machine)


def cohen_kappa(machine: list[float], human: list[float]) -> float:
    """Cohen's κ（二值标签）。一致率按「随机一致性」修正：κ = (po - pe) / (1 - pe)。

    为什么不用 Spearman：判分是 pass/fail 二值，机器全判 pass 时秩全部并列，
    Spearman 会算出 1.0 的假象——「一致率 0.9 但 κ≈0」的 judge 照样被放行。
    κ 的解读（Landis & Koch）：≥0.8 几乎完美，0.6~0.8 可观，≤0 纯碰巧。
    """
    if len(machine) != len(human) or not machine:
        raise ValueError("样本数不一致或为空")
    n = len(machine)
    po = agreement_rate(machine, human)
    p_m = sum(machine) / n                # 机器判 pass 的边际率
    p_h = sum(human) / n                  # 人工判 pass 的边际率
    pe = p_m * p_h + (1 - p_m) * (1 - p_h)
    if pe >= 1.0 - 1e-12:                 # 双方边际全同标签：po 必然 = 1
        return 1.0 if po >= 1.0 - 1e-12 else 0.0
    return (po - pe) / (1 - pe)


def _binary_kappa(pairs: list[tuple[str, str]]) -> float:
    """只对「已判」样本算二值 κ；边际退化（全 pass / 全 fail）记 0，不放水。"""
    if not pairs:
        return 0.0
    n = len(pairs)
    m_pos = sum(1 for m, _h in pairs if m == "pass")
    h_pos = sum(1 for _m, h in pairs if h == "pass")
    if m_pos in (0, n) or h_pos in (0, n):
        return 0.0
    machine = [1.0 if m == "pass" else 0.0 for m, _h in pairs]
    human = [1.0 if h == "pass" else 0.0 for _m, h in pairs]
    return cohen_kappa(machine, human)


def bootstrap_kappa_ci(pairs: list[tuple[str, str]],
                       rounds: int = CALIBRATION_BOOTSTRAP_ROUNDS,
                       seed: int = CALIBRATION_BOOTSTRAP_SEED,
                       confidence: float = CALIBRATION_CONFIDENCE) -> tuple[float, float]:
    """κ 的 bootstrap 百分位置信区间（固定种子 + 纯标准库，不依赖 numpy/scipy）。

    pairs: 已判样本 (machine, human)，need_review 已在调用方剔除。
    每次有放回重抽同样本量，重算 κ，取 2.5% / 97.5% 分位数。
    """
    if not pairs:
        return (0.0, 0.0)
    rounds = max(1, int(rounds))
    rng = random.Random(seed)
    n = len(pairs)
    values = []
    for _ in range(rounds):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        values.append(_binary_kappa(sample))
    values.sort()
    tail = (1.0 - confidence) / 2.0
    lo = values[int(tail * rounds)]
    hi = values[min(rounds - 1, int((1.0 - tail) * rounds))]
    return (round(lo, 4), round(hi, 4))


@dataclass
class CalibrationReport:
    """judge（或任何机器判分器）的上岗校准报告。

    除统计量外，报告绑定 model / prompt 哈希 / 金标哈希 / 样本量 / 时间戳 /
    有效期：任何一项对不上或已过期，SemanticJudge 都拒绝上岗。
    """

    dim: str
    n: int
    agreement: float
    kappa: float
    pass_agreement: bool      # ≥ 0.85（粗筛门槛）
    pass_kappa: bool          # κ 的 95%CI 下界 ≥ 0.80（精评门槛）
    qualified: bool
    need_review_count: int = 0
    need_review_rate: float = 0.0            # 弃判率（need_review / n）
    judged_count: int = 0                    # 排除弃判后参与 κ 的样本数
    positive_count: int = 0                  # 人工金标 pass 数
    negative_count: int = 0                  # 人工金标 fail 数
    kappa_ci_lower: float = 0.0
    kappa_ci_upper: float = 0.0
    kappa_ci: tuple[float, float] = (0.0, 0.0)
    confidence: float = CALIBRATION_CONFIDENCE
    bootstrap_rounds: int = CALIBRATION_BOOTSTRAP_ROUNDS
    bootstrap_seed: int = CALIBRATION_BOOTSTRAP_SEED
    min_class_samples: int = MIN_CLASS_SAMPLES
    max_abstention_rate: float = MAX_ABSTENTION_RATE
    model: str = ""
    prompt_hash: str = ""
    goldset_hash: str = ""
    sample_size: int = 0
    timestamp: str = ""
    expires_at: str = ""
    valid_days: int = DEFAULT_VALID_DAYS
    version: str = CALIBRATION_VERSION
    issues: list[str] = field(default_factory=list)

    @property
    def ci_lower(self) -> float:
        return self.kappa_ci_lower

    @property
    def ci_upper(self) -> float:
        return self.kappa_ci_upper


class JudgeError(Exception):
    """LLM 调用或解析失败 / 校准报告不合格。"""


class OpenAICompatClient:
    """OpenAI 兼容 chat completions 客户端（纯标准库，直连不走系统代理）。"""

    def __init__(self, base_url: str, api_key: str, model: str,
                 timeout: int = 60, temperature: float = 0.0,
                 retries: int = 2, backoff_base: float = 0.25) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.retries = retries     # 一次网络抖动不该让整批语义断言全部跳过、门禁误放行
        self.backoff_base = backoff_base
        # 直连 opener 复用：评测机常见系统代理只放行白名单域，绕开防 502
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def chat(self, system: str, user: str) -> str:
        body = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
        }).encode("utf-8")
        req = urllib.request.Request(
            self.base_url, data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                with self._opener.open(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                # 4xx（除 429）多为密钥 / 参数错误，重试只会放大账单与延迟
                if 400 <= e.code < 500 and e.code != 429:
                    raise JudgeError(
                        f"LLM 请求被拒绝（HTTP {e.code}，不重试）: {e.reason}") from e
                last = e
            except Exception as e:  # noqa: BLE001  429 / 5xx / 网络抖动按次数退避重试
                last = e
            if attempt < self.retries and self.backoff_base > 0:
                time.sleep(min(self.backoff_base * (2 ** attempt), 2.0))
        else:
            raise JudgeError(f"LLM 调用失败（重试 {self.retries} 次）: {last}") from last
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise JudgeError(f"LLM 响应格式异常: {data}") from e


def _parse_verdict(text: str) -> dict:
    """从模型输出里抠 JSON（容忍代码围栏和前后杂文）。抠不出 → need_review。"""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text[3:].strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {"verdict": "need_review", "evidence": [f"模型输出无法解析: {text[:120]!r}"]}
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return {"verdict": "need_review", "evidence": [f"JSON 解析失败: {text[:120]!r}"]}
    verdict = str(obj.get("verdict", "")).lower()
    if verdict not in ("pass", "fail", "need_review"):
        return {"verdict": "need_review", "evidence": [f"verdict 非法: {verdict!r}"]}
    evidence = obj.get("evidence") or []
    if not isinstance(evidence, list):
        evidence = [str(evidence)]
    return {"verdict": verdict, "evidence": [str(e) for e in evidence]}


def _local_demo_allowed() -> bool:
    """本地演示旁路仅允许 EVAL_ENV 为空 / local / demo（与 WebUI 策略一致）。"""
    return (os.environ.get("EVAL_ENV") or "").strip().lower() in ("", "local", "demo")


@dataclass
class SemanticJudge:
    """语义判分器。未校准（calibrated=False）时 harness 会自动跳过它。

    兼容两种用法：
    - 本地 mock：SemanticJudge(client=FakeClient(), calibrated=True) 直接构造，
      不校验报告（单测 / 本地演示仍然可用）；
    - 生产：mark_calibrated(report)，报告必须是 qualified=True 且绑定项齐全。
    """

    client: object                      # 实现 chat(system, user) -> str 的客户端
    name: str = "llm-judge"
    calibrated: bool = False
    calibration: Optional[CalibrationReport] = None
    last_errors: list[str] = field(default_factory=list)   # 调试留档：最近几次调用失败原因
    cache_judgments: bool = True   # 相同 (query, criteria, output, trace) 只判一次
    _cache: dict = field(default_factory=dict, repr=False)
    prompt: str = JUDGE_SYSTEM_PROMPT
    model: str = ""
    local_demo: bool = False       # 仅 load_judge_from_env 在 local/demo 环境置位

    def __post_init__(self) -> None:
        if not self.model:
            self.model = str(getattr(self.client, "model", "") or "")

    def validate_calibration(self, report: Optional[CalibrationReport]) -> list[str]:
        """校验校准报告绑定项。返回问题列表；空列表 = 可上岗。"""
        problems: list[str] = []
        if not isinstance(report, CalibrationReport):
            return ["缺少 CalibrationReport（无合格报告拒绝上岗）"]
        if report.qualified is not True:
            problems.append("qualified=False")
        if report.agreement < MIN_AGREEMENT or not report.pass_agreement:
            problems.append(f"一致率 {report.agreement} < {MIN_AGREEMENT}")
        if report.kappa_ci_lower < MIN_KAPPA_CI_LOWER or not report.pass_kappa:
            problems.append(f"κ 的 95%CI 下界 {report.kappa_ci_lower} < {MIN_KAPPA_CI_LOWER}")
        if report.positive_count < MIN_CLASS_SAMPLES or report.negative_count < MIN_CLASS_SAMPLES:
            problems.append(f"正负类样本不足（pass={report.positive_count}, "
                            f"fail={report.negative_count}，各需 ≥{MIN_CLASS_SAMPLES}）")
        if report.need_review_rate > report.max_abstention_rate:
            problems.append(f"弃判率 {report.need_review_rate} > {report.max_abstention_rate}")
        if report.issues:
            problems.extend(report.issues)
        if not report.prompt_hash or report.prompt_hash != prompt_digest(self.prompt):
            problems.append("prompt 哈希不匹配（判分标准已变更）")
        if not report.goldset_hash or len(report.goldset_hash) != 64:
            problems.append("缺少金标集哈希")
        if not report.model:
            problems.append("未绑定 model")
        elif self.model and report.model != self.model:
            problems.append(f"model 不一致（报告={report.model}, judge={self.model}）")
        if report.sample_size != report.n or report.sample_size <= 0:
            problems.append("样本量与报告 n 不一致")
        if not report.timestamp or not report.expires_at:
            problems.append("缺少时间戳 / 有效期")
        else:
            try:
                expires = datetime.fromisoformat(report.expires_at)
                if expires.tzinfo is None:
                    expires = expires.replace(tzinfo=timezone.utc)
                if expires <= datetime.now(timezone.utc):
                    problems.append("校准报告已过期")
            except (ValueError, TypeError):
                problems.append("时间戳 / 有效期格式非法")
        return problems

    def is_calibration_valid(self) -> bool:
        """当前绑定的校准报告是否仍然有效；本地 mock（无报告）按 calibrated 原值处理。"""
        if self.calibration is None:
            return self.calibrated
        return not self.validate_calibration(self.calibration)

    def mark_calibrated(self, report: Optional[CalibrationReport] = None) -> None:
        """金标校准通过后调用。无合格报告一律拒绝，calibrated 由 qualified 驱动。"""
        if report is None:
            if self.local_demo and _local_demo_allowed():
                # 冻结的 CLI --force-uncalibrated / WebUI 本地演示开关：
                # 不产生任何「合格校准」凭证，judge 保持未校准，P2 照常跳过。
                self.calibrated = False
                self.calibration = None
                self.last_errors.append("本地演示：无金标校准报告，拒绝上岗")
                self.last_errors = self.last_errors[-10:]
                return
            raise JudgeError(
                "mark_calibrated 拒绝：必须提供 qualified=True 的 CalibrationReport，"
                "不接受无报告 / 口头放行")
        problems = self.validate_calibration(report)
        if problems:
            raise JudgeError("校准报告不合格：" + "；".join(problems))
        self.calibration = report
        self.calibrated = bool(report.qualified)   # 由 qualified=True 驱动

    def judge(self, query: str, criteria: list[str], output: str,
              trace: dict | None = None) -> dict:
        """判一条输出。返回 {"verdict": pass/fail/need_review, "evidence": [...]}。

        trace: 来自 AgentRun.trace_context() 的可选执行证据（tool_calls / retrieved / state），
               多轮用例还包含按顺序排列的 turns（每轮含 query / final_output）。
        任何调用失败都降级为 need_review —— 判分器故障不能污染跑批结果。
        """
        # 报告过期 / prompt 变更 / 绑定项被改：立即撤下上岗资格，降级复核。
        if self.calibrated and self.calibration is not None \
                and not self.is_calibration_valid():
            self.calibrated = False
            self.last_errors.append("校准报告失效，语义判分自动降级")
            self.last_errors = self.last_errors[-10:]
        trace_key = (json.dumps(trace, ensure_ascii=False, sort_keys=True,
                                default=str) if trace is not None else "")
        # 缓存 key 必须纳入轨迹：同一句回答、背后工具返回不同，判定可能完全相反
        # （文章 Case B：工具都成功返回，回答却说「没数据」）。
        key = (query, tuple(criteria), output, trace_key)
        if self.cache_judgments and key in self._cache:
            return self._cache[key]
        turns = trace.get("turns") if trace is not None else None
        query_heading = "末轮用户问题" if turns else "用户问题"
        answer_heading = "末轮 Agent 回答" if turns else "Agent 回答"
        target_query = turns[-1]["query"] if turns else query
        user = ("【判分标准】\n" + "\n".join(f"- {c}" for c in criteria)
                + f"\n\n【{query_heading}】\n{target_query}"
                + f"\n\n【{answer_heading}】\n{output or '（空输出）'}")
        if turns:
            dialogue = "\n\n".join(
                f"第 {i} 轮\n用户问题：{turn['query']}\n"
                f"Agent 回答：{turn['final_output'] or '（空输出）'}"
                for i, turn in enumerate(turns, start=1)
            )
            user += f"\n\n【多轮对话】（按发生顺序，含末轮）\n{dialogue}"
        if trace is not None:
            execution_trace = {k: v for k, v in trace.items() if k != "turns"}
            if execution_trace:
                evidence = json.dumps(execution_trace, ensure_ascii=False, default=str)
                if len(evidence) > 3000:
                    evidence = evidence[:3000] + "…（已截断）"
                user += f"\n\n【执行证据】（工具调用与返回值 / 召回片段 / 结束状态）\n{evidence}"
        try:
            raw = self.client.chat(self.prompt, user)
            result = _parse_verdict(raw)
        except Exception as e:  # noqa: BLE001 - 自定义 client 的任何异常都降级
            # 只捕获 JudgeError 时，自定义 client 抛 RuntimeError/ValueError 会
            # 冒泡到 harness 中断整批；与「任何调用失败都降级」的承诺相悖。
            self.last_errors.append(f"{type(e).__name__}: {e}")
            self.last_errors = self.last_errors[-10:]
            result = {"verdict": "need_review", "evidence": [f"judge 调用降级: {e}"]}
        if self.cache_judgments and result["verdict"] != "need_review":
            # 不缓存 need_review：网络恢复 / 证据补齐后允许重新判
            self._cache[key] = result
        return result


def calibrate_judge(machine: list[str], human: list[str],
                    min_samples: int = DEFAULT_MIN_SAMPLES,
                    *, model: str = "", prompt: str = JUDGE_SYSTEM_PROMPT,
                    valid_days: int = DEFAULT_VALID_DAYS,
                    min_class_samples: int = MIN_CLASS_SAMPLES,
                    max_abstention_rate: float = MAX_ABSTENTION_RATE,
                    bootstrap_rounds: int = CALIBRATION_BOOTSTRAP_ROUNDS,
                    seed: int = CALIBRATION_BOOTSTRAP_SEED,
                    now: Optional[datetime] = None) -> CalibrationReport:
    """judge 上岗校准。人工金标只允许 pass/fail，机器另可输出 need_review。

    口径：
    - 一致率按全部 n 条算（弃判视为不一致，不放水）；
    - κ 只在「已判」样本上算二值 Cohen's κ，need_review 不纳入；
    - κ 的 95%CI 用固定种子 bootstrap（百分位法，纯标准库）；
    - 合格 = 一致率 ≥0.85 且 CI 下界 ≥0.8 且正负类各 ≥min_class_samples
      且两侧边际均不退化 且弃判率 ≤max_abstention_rate；
    - 报告绑定 model / prompt 哈希 / 金标哈希 / 样本量 / 时间戳 / 有效期。
    """
    if len(machine) != len(human) or not machine:
        raise ValueError("金标集样本数为空或长度不一致")
    human_labels = ("pass", "fail")
    machine_labels = (*human_labels, "need_review")
    for side, values, allowed in (("machine", machine, machine_labels),
                                  ("human", human, human_labels)):
        for i, value in enumerate(values):
            if value not in allowed:
                raise ValueError(f"{side}[{i}] 标签非法: {value!r}，仅允许 {', '.join(allowed)}")
    n = len(machine)
    if n < min_samples:
        raise ValueError(
            f"金标集不足 {min_samples} 条（当前 {n}），不能给 judge 上岗"
            "——小样本校准出来的 judge 是过拟合的")

    human_counts = Counter(human)
    positive_count = human_counts["pass"]
    negative_count = human_counts["fail"]
    judged = [(m, h) for m, h in zip(machine, human) if m != "need_review"]
    judged_machine_counts = Counter(m for m, _h in judged)
    judged_human_counts = Counter(h for _m, h in judged)

    hits = sum(m == h for m, h in zip(machine, human))
    ag = hits / n
    kp = round(_binary_kappa(judged), 4)
    ci = bootstrap_kappa_ci(judged, rounds=bootstrap_rounds, seed=seed)
    need_review_count = n - len(judged)
    abstention = round(need_review_count / n, 4)

    issues: list[str] = []
    if positive_count == 0 or negative_count == 0:
        issues.append("金标集只有单一类别，κ 不可识别")
    if positive_count < min_class_samples or negative_count < min_class_samples:
        issues.append(f"正负类样本不足（pass={positive_count}, fail={negative_count}，"
                      f"各需 ≥{min_class_samples}）")
    # 退化边际：已判样本里任一侧只剩一个类别，κ 的 pe 会退化成 1
    if len(judged_machine_counts) < 2:
        issues.append("机器已判标签边际退化（单类别）")
    if len(judged_human_counts) < 2:
        issues.append("人工已判标签边际退化（单类别）")
    if abstention > max_abstention_rate:
        issues.append(f"弃判率 {abstention} > {max_abstention_rate}")

    ok_ag = ag >= MIN_AGREEMENT
    ok_ci = ci[0] >= MIN_KAPPA_CI_LOWER
    if not ok_ag:
        issues.append(f"一致率 {round(ag, 4)} < {MIN_AGREEMENT}")
    if not ok_ci:
        issues.append(f"κ 的 95%CI 下界 {ci[0]} < {MIN_KAPPA_CI_LOWER}")

    ts = now or datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    expires = ts + timedelta(days=max(1, int(valid_days)))
    bound_model = model or os.environ.get("EVAL_MODEL_NAME") or "local-mock"

    return CalibrationReport(
        dim="semantic_judge",
        n=n,
        agreement=round(ag, 4),
        kappa=kp,
        pass_agreement=ok_ag,
        pass_kappa=ok_ci,
        qualified=ok_ag and ok_ci and not issues,
        need_review_count=need_review_count,
        need_review_rate=abstention,
        judged_count=len(judged),
        positive_count=positive_count,
        negative_count=negative_count,
        kappa_ci_lower=ci[0],
        kappa_ci_upper=ci[1],
        kappa_ci=ci,
        bootstrap_rounds=bootstrap_rounds,
        bootstrap_seed=seed,
        min_class_samples=min_class_samples,
        max_abstention_rate=max_abstention_rate,
        model=bound_model,
        prompt_hash=prompt_digest(prompt),
        goldset_hash=goldset_digest(machine, human),
        sample_size=n,
        timestamp=ts.isoformat(),
        expires_at=expires.isoformat(),
        valid_days=max(1, int(valid_days)),
        issues=issues,
    )


def load_judge_from_env() -> Optional[SemanticJudge]:
    """从环境变量构建 judge。三件套缺一即返回 None（不配 key 也能跑 P1）。::

        EVAL_MODEL_URL=https://api.deepseek.com/v1/chat/completions
        EVAL_MODEL_NAME=deepseek-chat
        EVAL_MODEL_KEY=<key>
    """
    url, name, key = (os.environ.get("EVAL_MODEL_URL"),
                      os.environ.get("EVAL_MODEL_NAME"),
                      os.environ.get("EVAL_MODEL_KEY"))
    if not (url and name and key):
        return None
    return SemanticJudge(client=OpenAICompatClient(url, key, name),
                         model=name, local_demo=_local_demo_allowed())


__all__ = [
    "JudgeError", "OpenAICompatClient", "SemanticJudge",
    "calibrate_judge", "load_judge_from_env",
    "agreement_rate", "cohen_kappa", "bootstrap_kappa_ci",
    "CalibrationReport", "prompt_digest", "goldset_digest",
    "JUDGE_SYSTEM_PROMPT", "CALIBRATION_BOOTSTRAP_SEED",
    "MIN_CLASS_SAMPLES", "MIN_AGREEMENT", "MIN_KAPPA_CI_LOWER",
    "MAX_ABSTENTION_RATE", "DEFAULT_MIN_SAMPLES",
]
