"""Data structures for CGS inference and evaluation."""
from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, Field


class JSONClient(Protocol):
    """A provider adapter returning a decoded JSON response."""

    def generate(self, prompt: str, temperature: float = 0.3, **kwargs: Any) -> Any:
        ...


class Document(BaseModel):
    """A transcript whose sentence indices are shared by inputs and boundaries."""

    id: str
    sentences: list[str]
    speakers: list[str | None] | None = None
    gt_boundaries: list[int] = Field(default_factory=list)
    gt_titles: list[str] = Field(default_factory=list)
    duration_seconds: float | None = None
    metadata: dict = Field(default_factory=dict)

    @property
    def n_segments(self) -> int:
        return len(self.gt_boundaries)

    @property
    def n_sentences(self) -> int:
        return len(self.sentences)


class BlueprintPhase(BaseModel):
    phase: str
    description: str


class SegmentDurationRange(BaseModel):
    min_seconds: float
    max_seconds: float


class ExpectedSegments(BaseModel):
    min: int
    max: int


class Blueprint(BaseModel):
    """Parsed Stage-1 record; omitted direct-route guidance gets internal defaults."""

    content_type: str
    structural_pattern: list[BlueprintPhase]
    boundary_signals: list[str]
    expected_segments: ExpectedSegments
    segment_duration_range: SegmentDurationRange
    cue_reliability: str | None = None
    fallback_required: bool | None = None
    fallback_reason: str | None = None


class SegmentPrediction(BaseModel):
    start_sentence: int
    title: str = ""
    phase: str = ""


class SegmentationResult(BaseModel):
    doc_id: str
    predictions: list[SegmentPrediction]
    predicted_boundaries: list[int] = Field(default_factory=list)
    blueprint: Blueprint | None = None
    fallback_used: bool = False
    metadata: dict = Field(default_factory=dict)

    def get_boundary_indices(self) -> list[int]:
        if self.predicted_boundaries:
            return sorted(self.predicted_boundaries)
        return sorted(p.start_sentence for p in self.predictions)
