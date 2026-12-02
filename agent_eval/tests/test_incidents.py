"""独立事故回归集：校验、回放、导出与失败映射。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from harness import AgentAdapter, AgentRun, BatchRunner
from incidents import (export_incident_evalset, load_incidents,
                       replay_incidents, save_incidents, validate_incident)


class Stub(AgentAdapter):
    def __init__(self, output):
        self.output = output

    def run(self, query, context):
        return AgentRun(query=query, final_output=self.output)


def _raw(cid="INC-CASE-1"):
    return {
        "incident_id": "INC-001", "source": "online",
        "missed_by": ["semantic"], "root_cause": "工具结果未采用",
        "expected_layer": "trajectory", "fixed_at": "v1.2",
        "case": {"id": cid, "query": "q", "severity": "blocker",
                 "response_contains": ["ok"], "dataset": "incident"},
    }


def test_incident_validation_and_dataset_normalization():
    incident = validate_incident(_raw())
    assert incident.case.dataset == "incident"
    assert incident.expected_layer == "trajectory"


def test_incident_requires_root_cause():
    raw = _raw()
    raw["root_cause"] = ""
    with pytest.raises(ValueError):
        validate_incident(raw)


def test_incident_rejects_invalid_expected_layer():
    raw = _raw()
    raw["expected_layer"] = "unknown"
    with pytest.raises(ValueError):
        validate_incident(raw)


def test_incident_roundtrip_and_duplicate_id_rejected(tmp_path):
    p = tmp_path / "incidents.json"
    incident = validate_incident(_raw())
    save_incidents(p, [incident])
    assert load_incidents(p)[0].incident_id == "INC-001"
    p.write_text(json.dumps([_raw(), _raw()]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_incidents(p)


def test_replay_incidents_maps_result_and_detects_regression(tmp_path):
    p = tmp_path / "incidents.json"
    save_incidents(p, [validate_incident(_raw())])
    result = replay_incidents(p, BatchRunner(Stub("bad")))
    assert result["total"] == 1 and result["failed"] == 1
    row = result["incidents"][0]
    assert row["incident_id"] == "INC-001"
    assert row["root_cause"] == "工具结果未采用"
    assert row["case_status"] == "failed"


def test_export_incident_evalset_refuses_overwrite(tmp_path):
    incidents = [validate_incident(_raw())]
    out = tmp_path / "regression.json"
    assert export_incident_evalset(out, incidents) == 1
    rows = json.loads(out.read_text(encoding="utf-8"))
    assert rows[0]["dataset"] == "regression"
    assert rows[0]["owner"] == "INC-001"
    with pytest.raises(FileExistsError):
        export_incident_evalset(out, incidents)
