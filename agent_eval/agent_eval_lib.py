"""门面模块：把 agent_eval 的核心 API 聚合到一个入口，方便外部项目导入。"""
from harness import (AgentAdapter, AgentRun, ToolCallRecord, BatchRunner,
                     EvalReport, assert_case, gate_decision,  # noqa: F401
                     default_tier_policy, write_snapshots, compare_reports,
                     format_compare, report_to_dict, collect_failures,
                     export_failures, promote_failures)
from evalset import (EvalCase, load_evalset, case_to_dict,   # noqa: F401
                     dataset_counts, tier_counts, RECOMMENDED_DATASETS,
                     VALID_TIERS, TIER_LABELS)
from coverage import CoverageLedger                               # noqa: F401
from replay import SnapshotStore, ReplayRunner                    # noqa: F401
from judge import (SemanticJudge, OpenAICompatClient,             # noqa: F401
                   calibrate_judge, load_judge_from_env,
                   agreement_rate, cohen_kappa, CalibrationReport)
from report import (build_ledger, render_coverage_html,                   # noqa: F401
                    render_coverage_text)
from review import (ReviewSignoff, SignoffSet,                            # noqa: F401
                    build_review_queue, export_review_queue, load_signoffs,
                    review_fingerprint, review_reasons, review_stats)
from convergence import (ReviewPolicy, ReviewCycleTracker,                # noqa: F401
                         finding_fingerprint, collect_findings,
                         changed_findings, summarize_review_history)
from reviewer_metrics import (load_review_feedback, reviewer_quality,       # noqa: F401
                              format_reviewer_quality)
from incidents import (Incident, load_incidents, save_incidents,           # noqa: F401
                       export_incident_evalset, replay_incidents)
