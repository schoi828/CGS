"""The schema parsing and boundary decoding used by conditional CGS."""
from __future__ import annotations

import copy
from typing import Any

from .models import (
    Blueprint, BlueprintPhase, ExpectedSegments, SegmentDurationRange,
    SegmentPrediction,
)

STRUCTURAL_FIELDS = ("structural_pattern", "boundary_signals", "segment_duration_range")


def _record_schema_error(client: Any, message: str) -> None:
    errors = getattr(client, "schema_errors", None)
    if isinstance(errors, list):
        errors.append(message[:300])


def parse_blueprint(data: Any, client: Any = None) -> Blueprint:
    """Parse conditional output using supported coercions and defaults.

    Only a literal false fallback flag and reliable/uncertain cue judgment permit
    the three guidance fields to be omitted. These defaults are never transmitted
    and the direct route never consumes them.
    """
    parsed = data
    if isinstance(data, dict):
        reliability = str(data.get("cue_reliability") or "").strip().lower()
        direct = data.get("fallback_required") is False and reliability in {
            "reliable", "uncertain",
        }
        parsed = copy.deepcopy(data)
        if direct:
            if "structural_pattern" not in parsed:
                parsed["structural_pattern"] = [
                    {"phase": "document", "description": "unused on direct route"}
                ]
            parsed.setdefault("boundary_signals", [])
            parsed.setdefault("segment_duration_range", {
                "min_seconds": 60, "max_seconds": 600,
            })
        elif any(field not in parsed for field in STRUCTURAL_FIELDS):
            _record_schema_error(client, "Missing required routed structural fields")
            raise ValueError(
                "Conditional output omitted structural fields without a valid direct-route decision"
            )
    try:
        return _parse_fields(parsed)
    except Exception as exc:
        _record_schema_error(client, str(exc))
        raise


def _parse_fields(data: Any) -> Blueprint:
    phases = []
    for item in data.get("structural_pattern", []):
        if isinstance(item, dict):
            phases.append(BlueprintPhase(
                phase=item.get("phase", "unknown"),
                description=item.get("description", ""),
            ))
    if not phases:
        raise ValueError("Blueprint has no structural phases")

    count = data.get("expected_segments", {})
    if isinstance(count, dict):
        expected = ExpectedSegments(
            min=int(count.get("min") or 3), max=int(count.get("max") or 10),
        )
    else:
        expected = ExpectedSegments(min=3, max=10)

    duration = data.get("segment_duration_range", {})
    if isinstance(duration, dict):
        duration_range = SegmentDurationRange(
            min_seconds=float(duration.get("min_seconds") or 60),
            max_seconds=float(duration.get("max_seconds") or 600),
        )
    else:
        duration_range = SegmentDurationRange(min_seconds=60, max_seconds=600)

    signals = data.get("boundary_signals", [])
    if not isinstance(signals, list):
        signals = [str(signals)]
    fallback = data.get("fallback_required")
    if isinstance(fallback, str):
        fallback = fallback.strip().lower() in {"true", "yes", "1"}
    elif fallback is not None:
        fallback = bool(fallback)

    return Blueprint(
        content_type=data.get("content_type", "unknown"),
        structural_pattern=phases,
        boundary_signals=signals,
        expected_segments=expected,
        segment_duration_range=duration_range,
        cue_reliability=data.get("cue_reliability"),
        fallback_required=fallback,
        fallback_reason=data.get("fallback_reason"),
    )


def attach_cue_indices(blueprint: Blueprint, raw: Any) -> None:
    """Attach generated cue indices to a parsed Stage-1 record."""
    try:
        cues = raw.get("boundary_cues_found") if isinstance(raw, dict) else None
        if isinstance(cues, list):
            anchors = []
            for cue in cues:
                if isinstance(cue, dict):
                    index = cue.get("sentence_index")
                    if isinstance(index, int) and index >= 0:
                        anchors.append(index)
            if anchors:
                object.__setattr__(blueprint, "_boundary_anchors", sorted(set(anchors)))
    except Exception:
        pass


def cue_indices(blueprint: Blueprint, n_sentences: int) -> list[int]:
    """Sort and filter direct-route cues, including the transcript start."""
    anchors = list(getattr(blueprint, "_boundary_anchors", []) or [])
    if 0 not in anchors:
        anchors = [0] + sorted(anchors)
    else:
        anchors = sorted(set(anchors))
    return [index for index in anchors if 0 <= index < n_sentences]


def parse_predictions(result: Any) -> list[SegmentPrediction]:
    """Parse supported Stage-2 shapes without accepting partial malformed output."""
    if isinstance(result, list):
        items = result
    elif isinstance(result, dict):
        items = result.get("segments", [result])
    else:
        raise ValueError("Stage-2 output must be a boundary array or object")
    if not isinstance(items, list):
        raise ValueError("Stage-2 segments must be an array")
    predictions = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Stage-2 boundary {index} must be an object")
        start = item.get("start_sentence")
        if start is None:
            raise ValueError(f"Stage-2 boundary {index} is missing start_sentence")
        predictions.append(SegmentPrediction(
            start_sentence=int(start), title=str(item.get("title", "")),
            phase=str(item.get("phase", "")),
        ))
    return predictions


def deduplicate_predictions(
    predictions: list[SegmentPrediction], tolerance: int = 2,
) -> list[SegmentPrediction]:
    """Merge neighboring gaps up to tolerance, preserving the upper-median item.

    Merging is transitive: indices 0, 2, 4 form one cluster at tolerance 2.
    This function deliberately neither clips indices nor adds a start boundary.
    """
    if not predictions:
        return []
    ordered = sorted(predictions, key=lambda item: item.start_sentence)
    clusters = [[ordered[0]]]
    for prediction in ordered[1:]:
        low = min(item.start_sentence for item in clusters[-1])
        high = max(item.start_sentence for item in clusters[-1])
        if (prediction.start_sentence - high) <= tolerance or abs(prediction.start_sentence - low) <= tolerance:
            clusters[-1].append(prediction)
        else:
            clusters.append([prediction])
    deduped = []
    for cluster in clusters:
        starts = sorted(item.start_sentence for item in cluster)
        middle = starts[len(starts) // 2]
        representative = next(
            (item for item in cluster if item.start_sentence == middle), cluster[0],
        )
        deduped.append(SegmentPrediction(
            start_sentence=middle, title=representative.title, phase=representative.phase,
        ))
    return deduped
