"""Conditional CGS: cue extraction, fixed gate and semantic fallback."""
from __future__ import annotations

import copy
from importlib.resources import files
import logging

from .models import Blueprint, Document, JSONClient, SegmentPrediction, SegmentationResult
from .parsing import (
    attach_cue_indices, cue_indices, deduplicate_predictions,
    parse_blueprint, parse_predictions,
)
from .recovery import recover

logger = logging.getLogger("cgs.pipeline")


def _template(name: str) -> str:
    return files("cgs.prompts").joinpath(name).read_text(encoding="utf-8")


def build_stage1_prompt(doc: Document, template: str | None = None) -> str:
    numbered = "\n".join(f"[{index}] {sentence}" for index, sentence in enumerate(doc.sentences))
    return (template if template is not None else _template("stage1.txt")).format(
        numbered_sentences=numbered,
    )


def generate_blueprint(
    doc: Document, llm: JSONClient, *, temperature: float = 0.3,
    template: str | None = None,
) -> Blueprint | None:
    """Generate and parse Stage 1 with one schema-feedback retry."""
    prompt = build_stage1_prompt(doc, template)
    try:
        raw = llm.generate(prompt, temperature=temperature)
        if hasattr(llm, "parsed_stage1"):
            llm.parsed_stage1 = copy.deepcopy(raw)
        blueprint = parse_blueprint(raw, llm)
        attach_cue_indices(blueprint, raw)
        return blueprint
    except Exception as exc:
        first_error = str(exc)
        logger.warning("Blueprint generation attempt 1 failed for doc %s: %s", doc.id, first_error)
    retry_prompt = prompt + _template("stage1_retry.txt").format(error=first_error)
    try:
        raw = llm.generate(retry_prompt, temperature=temperature)
        if hasattr(llm, "parsed_stage1"):
            llm.parsed_stage1 = copy.deepcopy(raw)
        blueprint = parse_blueprint(raw, llm)
        attach_cue_indices(blueprint, raw)
        return blueprint
    except Exception as exc:
        logger.error("Blueprint generation failed for doc %s after retry: %s", doc.id, exc)
        return None


def route_to_stage2(blueprint: Blueprint) -> bool:
    reliability = str(blueprint.cue_reliability or "").strip().lower()
    return bool(blueprint.fallback_required) or reliability == "unreliable"


def _routing_metadata(blueprint: Blueprint) -> dict:
    return {
        "self_route_mode": "llm",
        "cue_reliability": blueprint.cue_reliability,
        "fallback_required": blueprint.fallback_required,
        "fallback_reason": blueprint.fallback_reason,
    }


def direct_result(doc: Document, blueprint: Blueprint) -> SegmentationResult:
    indices = cue_indices(blueprint, doc.n_sentences)
    return SegmentationResult(
        doc_id=doc.id,
        predictions=[SegmentPrediction(start_sentence=index) for index in indices],
        predicted_boundaries=indices,
        blueprint=blueprint,
        fallback_used=False,
        metadata={
            "mode": "cues_only",
            "n_cues": len(indices),
            "n_cues_before_validation": len(indices),
            **_routing_metadata(blueprint),
        },
    )


def build_stage2_prompt(doc: Document, blueprint: Blueprint) -> str:
    phases = "\n".join(
        f"  {index}. {phase.phase}: {phase.description}"
        for index, phase in enumerate(blueprint.structural_pattern, 1)
    )
    numbered = "\n".join(f"[{index}] {sentence}" for index, sentence in enumerate(doc.sentences))
    return _template("stage2.txt").format(
        content_type="spoken document",
        formatted_phases=phases,
        boundary_signals=", ".join(blueprint.boundary_signals),
        min_segments=blueprint.expected_segments.min,
        max_segments=blueprint.expected_segments.max,
        min_duration=blueprint.segment_duration_range.min_seconds,
        max_duration=blueprint.segment_duration_range.max_seconds,
        exemplars_block="", prev_context="", numbered_sentences=numbered,
    )


def segment_with_blueprint(
    doc: Document, llm: JSONClient, blueprint: Blueprint, *,
    temperature: float = 0.3, prompt: str | None = None,
) -> SegmentationResult:
    """Run full-transcript Stage 2 and record generation failures."""
    if prompt is None:
        prompt = build_stage2_prompt(doc, blueprint)
    predictions = []
    generation_errors = []
    first_call = len(getattr(llm, "calls", []))
    try:
        predictions = parse_predictions(llm.generate(prompt, temperature=temperature))
    except Exception as exc:
        generation_errors.append(f"{type(exc).__name__}: {exc}")
    calls = getattr(llm, "calls", [])
    # Earlier calls may belong to Stage 1 or a recovered provider retry.
    if len(calls) > first_call and isinstance(calls[-1], dict):
        recorded_error = calls[-1].get("generation_error")
        if recorded_error and str(recorded_error) not in generation_errors:
            generation_errors.append(str(recorded_error))
    failure_metadata = {}
    if generation_errors:
        window_errors = [
            f"Guided segmentation failed for window in doc {doc.id}: {error}"
            for error in generation_errors
        ]
        failure_metadata = {
            "generation_error": "; ".join(generation_errors),
            "window_errors": window_errors,
        }
        for error in window_errors:
            logger.warning("%s", error)
    predictions = deduplicate_predictions(predictions)
    if not predictions:
        predictions = [SegmentPrediction(start_sentence=0, title="Full document")]
    reliability = str(blueprint.cue_reliability or "").strip().lower()
    reasons = []
    if route_to_stage2(blueprint):
        reasons.append(f"self_route:llm:{reliability or 'unknown'}")
        route_text = f"{(blueprint.content_type or '').lower()} {(blueprint.fallback_reason or '').lower()}"
        if any(term in route_text for term in (
            "assembled", "spliced", "stitched", "concatenated", "edit cut",
            "editing cut", "synthetic boundary", "unrelated meetings", "no speaker-produced",
        )):
            reasons.append("assembled_keyword")
    return SegmentationResult(
        doc_id=doc.id, predictions=predictions,
        predicted_boundaries=[item.start_sentence for item in predictions],
        blueprint=blueprint,
        metadata={
            "mode": "cues_only_stage2",
            "stage2_reasons": reasons,
            "pre_stage2_n_cues": len(getattr(blueprint, "_boundary_anchors", []) or []),
            **_routing_metadata(blueprint),
            "routed_leaf": None,
            **failure_metadata,
        },
    )


def segment(
    doc: Document, llm: JSONClient, *, temperature: float = 0.3,
    stage1_temperature: float | None = None, stage1_template: str | None = None,
) -> SegmentationResult:
    """Segment a document with conditional CGS and retain emergency outcomes."""
    if not doc.sentences:
        raise ValueError(f"Document {doc.id!r} has no sentences to segment")
    blueprint = generate_blueprint(
        doc, llm, temperature=temperature if stage1_temperature is None else stage1_temperature,
        template=stage1_template,
    )
    if blueprint is None:
        logger.warning("Blueprint generation failed for doc %s, falling back to emergency recovery", doc.id)
        return recover(doc, llm, temperature=temperature)
    if route_to_stage2(blueprint):
        return segment_with_blueprint(doc, llm, blueprint, temperature=temperature)
    return direct_result(doc, blueprint)
