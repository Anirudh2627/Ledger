"""Schemas for RCA scenarios, evaluation truth, and normalized results."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class RCABaseModel(BaseModel):
    """Base model that rejects undeclared fields."""

    model_config = ConfigDict(extra="forbid")


class IncidentScenario(RCABaseModel):
    """Incident description and observed signals shown to the system under test."""

    scenario_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    service: str = Field(min_length=1)
    environment: str = Field(min_length=1)
    logs: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)
    traces: list[str] = Field(default_factory=list)


class EvidenceReference(RCABaseModel):
    """Expected evidence and the source that provides it."""

    evidence_id: str = Field(min_length=1)
    evidence_type: str = Field(min_length=1)
    source: str = Field(min_length=1)
    description: str = Field(min_length=1)
    expected_observation: str = Field(min_length=1)


class TimelineEvent(RCABaseModel):
    timestamp: str = Field(min_length=1)
    event: str = Field(min_length=1)


class GroundTruth(RCABaseModel):
    """Evaluation-only truth. Never expose this to the system under test."""

    root_cause: str = Field(min_length=1)
    causal_chain: list[str] = Field(min_length=1)
    decoy_hypotheses: list[str] = Field(default_factory=list)
    expected_evidence: list[EvidenceReference] = Field(default_factory=list)
    timeline: list[TimelineEvent] = Field(default_factory=list)
    remediation: str = Field(min_length=1)


class RCAResult(RCABaseModel):
    """Normalized RCA output produced by the system under test."""

    predicted_root_cause: str = Field(min_length=1)
    supporting_evidence: list[str] = Field(default_factory=list)
    rejected_hypotheses: list[str] = Field(default_factory=list)
    timeline: list[TimelineEvent] = Field(default_factory=list)
    remediation: str = Field(min_length=1)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
