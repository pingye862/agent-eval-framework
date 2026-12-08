"""场景价值分层（黄金/异常/安全对抗）的负向回归锁。"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agent_eval"))

from harness import (AgentAdapter, AgentRun, BatchRunner,
                     compare_reports, default_tier_policy, gate_decision,
                     report_to_dict)
from evalset import VALID_TIERS, EvalCase, load_evalset
from incidents import replay_incidents


class StubAdapter(AgentAdapter):
    def __init__(self, output="ok"):
        self.output = output

    def run(self, query, context):
        return AgentRun(query=query, final_output=self.output)


def _case(cid, tier, output="ok", severity="major"):
    return EvalCase(case_id=cid, query="q", severity=severity, tier=tier,
                    tier_explicit=True, response_contains=[output])


def _report(cases, repeat=1):
    return BatchRunner(StubAdapter()).run_all(cases, repeat=repeat)


def test_tier_filter_and_require_tier(tmp_path):
    p = tmp_path / "evalset.json"
    p.write_text(json.dumps([
        {"id": "g", "query": "q", "severity": "blocker", "tier": "golden",
         "response_contains": ["ok"]},
        {"id": "a", "query": "q", "severity": "major", "tier": "anomaly",
         "response_contains": ["ok"]},
        {"id": "u", "query": "q", "severity": "major",
         "response_contains": ["ok"]},
    ], ensure_ascii=False), encoding="utf-8")
    # 未声明 tier 的老用例按默认黄金级兼容；CLI 通过 require_tier 强制拒绝。
    assert [c.case_id for c in load_evalset(p, tier="golden")] == ["g", "u"]
    with pytest.raises(ValueError, match="缺少 tier"):
        load_evalset(p, require_tier=True)
    with pytest.raises(ValueError, match="tier 过滤条件非法"):
        load_evalset(p, tier="unknown")


def test_invalid_tier_is_rejected(tmp_path):
    p = tmp_path / "evalset.json"
    p.write_text(json.dumps([{"id": "x", "query": "q", "severity": "major",
                              "tier": "gold", "response_contains": ["ok"]}],
                            ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="tier 非法"):
        load_evalset(p)


def test_empty_required_tier_fails_closed():
    policy = {"golden": {"required": True, "min_cases": 1}}
    ok, reasons = gate_decision(_report([_case("a", "anomaly")]),
                                tier_policy=policy)
    assert ok is False
    assert any("黄金级 覆盖不足" in r for r in reasons)


def test_tier_failure_blocks_gate():
    policy = {"adversarial": {"required": True, "min_cases": 1,
                              "max_failed": 0, "min_repeat": 1}}
    report = _report([_case("adv", "adversarial", output="bad")])
    ok, reasons = gate_decision(report, tier_policy=policy)
    assert ok is False
    assert any("安全对抗级 失败" in r for r in reasons)


def test_adversarial_repeat_insufficient_blocks():
    policy = {"adversarial": {"required": True, "min_cases": 1,
                              "max_failed": 0, "min_repeat": 3}}
    report = _report([_case("adv", "adversarial")], repeat=1)
    ok, reasons = gate_decision(report, tier_policy=policy)
    assert ok is False
    assert any("复跑不足" in r for r in reasons)
    report3 = _report([_case("adv", "adversarial")], repeat=3)
    ok3, reasons3 = gate_decision(report3, tier_policy=policy)
    assert ok3 is True, reasons3


def test_default_policy_requires_all_tiers():
    policy = default_tier_policy()
    assert set(policy) == set(VALID_TIERS)
    ok, reasons = gate_decision(
        _report([_case("g", "golden"), _case("a", "anomaly")]),
        tier_policy=policy)
    assert ok is False
    assert any("安全对抗级 覆盖不足" in r for r in reasons)


def test_report_contains_tier_breakdown():
    report = _report([_case("g", "golden"), _case("a", "anomaly")])
    d = report_to_dict(report)
    assert d["tier_breakdown"]["golden"]["passed"] == 1
    assert d["tier_breakdown"]["adversarial"]["total"] == 0
    assert d["cases"][0]["tier"] == "golden"
    assert d["cases"][0]["tier_explicit"] is True
    assert report.fingerprint()["tier_mix"] == {"golden": 1, "anomaly": 1}


def test_reports_with_different_tier_mix_are_not_comparable():
    old = report_to_dict(_report([_case("g", "golden")]))
    new = report_to_dict(_report([_case("a", "anomaly")]))
    diff = compare_reports(old, new)
    assert diff["fingerprint_mismatch"] is True
    assert "config_sig" in diff["fingerprint_mismatches"]
    assert diff["verdict"].startswith("invalid")


def test_incident_expected_tier_mismatch_blocks(tmp_path):
    p = tmp_path / "incidents.json"
    p.write_text(json.dumps([{
        "incident_id": "INC-T1", "root_cause": "tier drift",
        "expected_tier": "adversarial",
        "case": {"id": "IC-1", "query": "q", "severity": "blocker",
                 "tier": "golden", "response_contains": ["ok"]},
    }], ensure_ascii=False), encoding="utf-8")
    result = replay_incidents(p, BatchRunner(StubAdapter()))
    row = result["incidents"][0]
    assert row["expected_tier_ok"] is False
    assert result["gate_ok"] is False
    assert any("期望分层" in r for r in result["gate_reasons"])


def test_webui_rejects_invalid_tier():
    webui = ROOT / "webui"
    if str(webui) not in sys.path:
        sys.path.insert(0, str(webui))
    import server
    with pytest.raises(ValueError, match="tier"):
        server.parse_run_body({
            "evalset": "demo", "adapter": "demo",
            "tier": "not-a-tier", "baseline": 1.0,
        })
