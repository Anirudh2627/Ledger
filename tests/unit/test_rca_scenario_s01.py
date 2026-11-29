"""Fixture validation for RCA scenario S01."""

from __future__ import annotations

import json
from pathlib import Path

from ledger.rca.schemas import GroundTruth, IncidentScenario

FIXTURE_DIR = Path(__file__).parents[1] / "fixtures" / "rca"


def load_json(filename: str) -> dict:
    return json.loads((FIXTURE_DIR / filename).read_text(encoding="utf-8"))


def test_s01_incident_loads() -> None:
    incident = IncidentScenario.model_validate(load_json("s01_incident.json"))
    assert incident.scenario_id == "S01"
    assert incident.service == "checkout"


def test_s01_contains_trace_evidence() -> None:
    incident = IncidentScenario.model_validate(load_json("s01_incident.json"))
    assert incident.traces
    assert any("connection acquired" in trace for trace in incident.traces)
    assert any("connection-release" in trace for trace in incident.traces)


def test_s01_ground_truth_loads() -> None:
    truth = GroundTruth.model_validate(load_json("s01_ground_truth.json"))
    assert "connection" in truth.root_cause.lower()
    assert len(truth.causal_chain) >= 3
    assert len(truth.expected_evidence) >= 3


def test_s01_ground_truth_is_not_exposed_in_incident() -> None:
    incident = IncidentScenario.model_validate(load_json("s01_incident.json"))
    public_payload = json.dumps(incident.model_dump()).lower()
    assert "root_cause" not in public_payload
    assert "causal_chain" not in public_payload
    assert "remediation" not in public_payload
    assert "ground_truth" not in public_payload
