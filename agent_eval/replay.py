"""快照与单变量回放。

- 快照：锁定召回结果 / 提示词版本，回放的确定性来源
- 回放三种情形：换提示词 / 换模型 / 换知识库 —— 一次只改一个
- 回放门禁四档：提升可合并 / 保持不合并 / 显著下降需排查 / 环境不稳本次作废
- promote 需统计证据：样本量 ≥30 且两侧 Wilson 95%CI 不重叠，
  否则一律 hold（小样本上的固定 pp 阈值不可信）
"""
from __future__ import annotations

import copy
import math
from dataclasses import replace
from typing import Callable, Optional

from models import GateVerdict, Snapshot


class ReplayError(Exception):
    pass


# ---------- 统计门禁：样本量 + Wilson 95%CI ----------
# 固定 pp 阈值只在样本量足够且置信区间不重叠时才可信；
# 小样本上 +15pp 也可能纯粹是抽样波动。

WILSON_Z = 1.96                 # 95% 置信水平
MIN_COMPARE_SAMPLES = 30        # 低于该样本量不得仅凭固定 pp 阈值 promote


def wilson_interval(k: float, n: int, z: float = WILSON_Z
                    ) -> Optional[tuple[float, float]]:
    """成功数 k / 样本量 n 的 Wilson 95% 置信区间，截断到 [0, 1]。

    样本量非法（非正整数）或 k 非数时返回 None —— 调用方据此降级为
    「无法统计校验」，不得凭空造出区间。
    """
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        return None
    if isinstance(k, bool) or not isinstance(k, (int, float)) \
            or not math.isfinite(float(k)):
        return None
    k = max(0, min(n, int(round(k))))
    p = k / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def promote_stats_ok(old_rate: float, new_rate: float,
                     old_n: Optional[int], new_n: Optional[int],
                     z: float = WILSON_Z,
                     min_samples: int = MIN_COMPARE_SAMPLES
                     ) -> tuple[bool, dict]:
    """promote 的统计双重检验：样本量达标 且 两侧 Wilson 95%CI 不重叠。

    返回 (是否达标, 统计明细)。样本量未知 / 不足或 CI 重叠时为 False，
    明细里带 reason，供 compare_reports 生成 hold 结论。
    """
    stats: dict = {"old_n": old_n, "new_n": new_n,
                   "old_ci": None, "new_ci": None,
                   "ci_overlap": None, "sufficient_samples": None,
                   "min_samples": min_samples}
    if old_n is None or new_n is None:
        stats["reason"] = "sample_size_unknown"
        return False, stats
    stats["sufficient_samples"] = old_n >= min_samples and new_n >= min_samples
    if not stats["sufficient_samples"]:
        stats["reason"] = "insufficient_samples"
        return False, stats
    old_ci = wilson_interval(round(float(old_rate) * old_n), old_n, z)
    new_ci = wilson_interval(round(float(new_rate) * new_n), new_n, z)
    if old_ci is None or new_ci is None:
        stats["reason"] = "sample_size_unknown"
        return False, stats
    stats["old_ci"] = [round(old_ci[0], 4), round(old_ci[1], 4)]
    stats["new_ci"] = [round(new_ci[0], 4), round(new_ci[1], 4)]
    # 新区间下界未越过旧区间上界 → 两区间不重叠，提升才不算抽样波动
    stats["ci_overlap"] = new_ci[0] <= old_ci[1]
    if stats["ci_overlap"]:
        stats["reason"] = "ci_overlap"
        return False, stats
    return True, stats


class SnapshotStore:
    """快照库。按 trace_id 存取，写入后不可变（用 dataclasses.replace 派生新快照）。"""

    def __init__(self) -> None:
        self._snapshots: dict[str, Snapshot] = {}

    def save(self, snap: Snapshot) -> None:
        if snap.trace_id in self._snapshots:
            raise ReplayError(f"trace {snap.trace_id} 已存在，快照不可覆盖")
        self._snapshots[snap.trace_id] = copy.deepcopy(snap)

    def get(self, trace_id: str) -> Snapshot:
        if trace_id not in self._snapshots:
            raise KeyError(f"trace {trace_id} 不在快照库中")
        return copy.deepcopy(self._snapshots[trace_id])

    def derive(self, trace_id: str, **changes) -> Snapshot:
        """从既有快照派生一个改了变量的新快照。这就是「只改一个变量」的机械保证。"""
        if not changes:
            raise ReplayError("至少要改一个变量")
        if len(changes) > 1:
            raise ReplayError(
                f"一次只允许改一个变量，收到 {len(changes)} 个：{list(changes)}"
            )
        return replace(self.get(trace_id), **changes)


class ReplayRunner:
    """执行回放并对结果打门禁。"""

    # 阈值是设计值，落地前必须用真实数据校准
    PROMOTE_GAIN = 0.10        # 提升 ≥ 10pp → 可合并
    INVESTIGATE_DROP = 0.20    # 下降 ≥ 20pp → 排查
    NOISE_BAND = 0.03          # |差值| ≤ 3pp 视为噪声 → 作废重跑
    PROMOTE_MIN_SAMPLES = MIN_COMPARE_SAMPLES   # promote 还需样本量达标

    def __init__(self, agent_fn: Callable[[Snapshot], float]) -> None:
        """
        agent_fn: 给一个快照，跑一遍被测 Agent，返回该维度的得分（0~1）。
                  实际项目里这一步会调真实链路并采样 judge，这里抽象掉。
        """
        self.agent_fn = agent_fn

    def run(self, base: Snapshot, **changes) -> tuple[Snapshot, float]:
        derived = SnapshotStore()
        derived.save(base)
        variant = derived.derive(base.trace_id, **changes)
        return variant, self.agent_fn(variant)

    def gate(self, baseline_score: float, replay_score: float,
             n_baseline: Optional[int] = None,
             n_replay: Optional[int] = None) -> GateVerdict:
        """四档门禁（含「下降但未超阈值」这一档）。

        n_baseline / n_replay: 两侧各自的样本量（有效判定用例数）。
        两者都提供时，promote 不再只看固定 pp 阈值：还要求样本量
        ≥ PROMOTE_MIN_SAMPLES 且两侧 Wilson 95%CI 不重叠；
        样本不足或 CI 重叠一律降级为 HOLD，等更多证据。
        未提供样本量时保持原有阈值行为（调用方自行承担小样本风险）。
        """
        delta = replay_score - baseline_score

        if abs(delta) <= self.NOISE_BAND:
            # 噪声带内 —— 无法归因，本次作废，重跑或加样本
            return GateVerdict.INVALID
        if delta >= self.PROMOTE_GAIN:
            if n_baseline is not None and n_replay is not None:
                ok, _info = promote_stats_ok(baseline_score, replay_score,
                                             n_baseline, n_replay,
                                             min_samples=self.PROMOTE_MIN_SAMPLES)
                if not ok:
                    return GateVerdict.HOLD
            return GateVerdict.PROMOTE
        if delta <= -self.INVESTIGATE_DROP:
            return GateVerdict.INVESTIGATE
        # 剩下的一档：下降超过噪声带但未到排查线 —— 保持不合并，等更多证据
        return GateVerdict.HOLD
