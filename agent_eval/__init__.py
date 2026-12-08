"""agent_eval：Agent 评测框架包入口。

仓库内的模块用「顶层互导」（from models import ...）以兼容直接以文件方式
运行（examples CLI、webui）。包入口在这里做一次兼容装配：

1. 把包目录加入 sys.path，使子模块的顶层互导在任何导入方式下都能解析；
2. 以顶层名导入全部子模块，并注册到 sys.modules["agent_eval.<name>"]，
   使 `import agent_eval.harness` 与顶层 `import harness` 拿到同一个模块
   对象（isinstance / 单例一致）；
3. re-export 核心 API，使 `from agent_eval import agent_eval_lib` 及
   `from agent_eval import BatchRunner, gate_decision, ...` 直接可用。
"""
from __future__ import annotations

import importlib as _importlib
import os as _os
import sys as _sys

__version__ = "0.3.0"

_PKG_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _PKG_DIR not in _sys.path:
    _sys.path.insert(0, _PKG_DIR)

_SUBMODULES = (
    "models", "attribution", "evalset", "coverage", "replay", "judge",
    "report", "review", "convergence", "reviewer_metrics", "incidents",
    "harness", "agent_eval_lib",
)

for _name in _SUBMODULES:
    _module = _importlib.import_module(_name)
    # 顶层名与包名指向同一模块对象，避免双份类定义
    _sys.modules.setdefault(f"agent_eval.{_name}", _module)
    globals()[_name] = _module

from replay import (ReplayError, wilson_interval, promote_stats_ok,  # noqa: E402,F401
                    SnapshotStore, ReplayRunner)

from agent_eval_lib import (              # noqa: E402,F401
    AgentAdapter, AgentRun, ToolCallRecord, BatchRunner, EvalReport,
    assert_case, gate_decision, default_tier_policy, write_snapshots,
    compare_reports, format_compare, report_to_dict, collect_failures,
    export_failures, promote_failures,
    EvalCase, load_evalset, case_to_dict, dataset_counts, tier_counts,
    RECOMMENDED_DATASETS, VALID_TIERS, TIER_LABELS,
    CoverageLedger, build_ledger, render_coverage_html, render_coverage_text,
    SnapshotStore, ReplayRunner,
    SemanticJudge, OpenAICompatClient, calibrate_judge, load_judge_from_env,
    agreement_rate, cohen_kappa, CalibrationReport,
    ReviewSignoff, SignoffSet, build_review_queue, export_review_queue,
    load_signoffs, review_fingerprint, review_reasons, review_stats,
    ReviewPolicy, ReviewCycleTracker, finding_fingerprint, collect_findings,
    changed_findings, summarize_review_history,
    load_review_feedback, reviewer_quality, format_reviewer_quality,
    Incident, load_incidents, save_incidents, export_incident_evalset,
    replay_incidents,
)

__all__ = [
    "__version__",
    # harness
    "AgentAdapter", "AgentRun", "ToolCallRecord", "BatchRunner", "EvalReport",
    "assert_case", "gate_decision", "default_tier_policy", "write_snapshots",
    "compare_reports", "format_compare", "report_to_dict", "collect_failures",
    "export_failures", "promote_failures",
    # evalset
    "EvalCase", "load_evalset", "case_to_dict", "dataset_counts", "tier_counts",
    "RECOMMENDED_DATASETS", "VALID_TIERS", "TIER_LABELS",
    # coverage / report
    "CoverageLedger", "build_ledger", "render_coverage_html",
    "render_coverage_text",
    # replay
    "SnapshotStore", "ReplayRunner", "ReplayError", "wilson_interval",
    "promote_stats_ok",
    # judge
    "SemanticJudge", "OpenAICompatClient", "calibrate_judge",
    "load_judge_from_env", "agreement_rate", "cohen_kappa",
    "CalibrationReport",
    # review
    "ReviewSignoff", "SignoffSet", "build_review_queue",
    "export_review_queue", "load_signoffs", "review_fingerprint",
    "review_reasons", "review_stats",
    # convergence
    "ReviewPolicy", "ReviewCycleTracker", "finding_fingerprint",
    "collect_findings", "changed_findings", "summarize_review_history",
    # reviewer metrics
    "load_review_feedback", "reviewer_quality", "format_reviewer_quality",
    # incidents
    "Incident", "load_incidents", "save_incidents", "export_incident_evalset",
    "replay_incidents",
]
