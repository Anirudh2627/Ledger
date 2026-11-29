"""Unit tests for RCA schema validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ledger.rca.schemas import (
    EvidenceReference,
    GroundTruth,
    IncidentScenario,
    RCAResult,
    TimelineEvent,
)

pytestmark = pytest.mark.unit


def make_incident() -> IncidentScenario:
    return IncidentScenario(
        scenario_id="S01",
        title="Checkout latency spike",
        description="Checkout latency increased following a period of normal operation.",
        service="checkout",
        environment="staging",
        logs=["Timeouts observed in checkout requests"],
        metrics=["p99 latency increased"],
        events=["A deployment occurred recently"],
    )


def test_incident_scenario_accepts_valid_input() -> None:
    incident = make_incident()
    assert incident.scenario_id == "S01"
    assert incident.service == "checkout"


def test_incident_scenario_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        IncidentScenario(
            scenario_id="S01",
            title="Checkout latency spike",
            description="Checkout latency increased.",
            service="checkout",
            environment="staging",
            root_cause="Database connection pool exhaustion",
        )


def test_incident_serialization_does_not_include_ground_truth() -> None:
    incident = make_incident()
    payload = incident.model_dump()

    assert "root_cause" not in payload
    assert "causal_chain" not in payload
    assert "expected_evidence" not in payload


def test_ground_truth_keeps_evaluation_evidence_separate() -> None:
    evidence = EvidenceReference(
        evidence_id="E01",
        evidence_type="metric",
        source="checkout.log",
        description="Connection pool utilization",
        expected_observation="Connection pool reached its configured limit.",
    )
    truth = GroundTruth(
        root_cause="Database connection pool exhaustion",
        causal_chain=["Deployment reduced pool size", "Connections were exhausted"],
        expected_evidence=[evidence],
        remediation="Restore the connection pool size.",
    )

    assert truth.expected_evidence == [evidence]
    assert "root_cause" in truth.model_dump()


def test_timeline_event_rejects_empty_fields() -> None:
    with pytest.raises(ValidationError):
        TimelineEvent(timestamp="", event="Deployment completed")


def test_rca_result_validates_confidence_bounds() -> None:
    with pytest.raises(ValidationError):
        RCAResult(
            predicted_root_cause="Database connection pool exhaustion",
            remediation="Restore the connection pool size.",
            confidence=1.1,
        )
