"""Synthetic regression cases; no benchmark transcripts or saved model outputs."""
import copy
import hashlib
from importlib.resources import files
import logging

import pytest

from cgs.models import Document, SegmentPrediction
from cgs.parsing import deduplicate_predictions, parse_blueprint, parse_predictions
from cgs.pipeline import build_stage2_prompt, generate_blueprint, segment, segment_with_blueprint
from cgs.recovery import WindowManager


class ScriptedClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.schema_errors = []
        self.parsed_stage1 = None

    def generate(self, prompt, temperature=.3, **kwargs):
        self.calls.append((prompt, temperature, kwargs))
        value = next(self.responses)
        if isinstance(value, BaseException):
            raise value
        return copy.deepcopy(value)


def document(n=10):
    return Document(id="synthetic", sentences=[f"Sentence {index}." for index in range(n)])


def direct(**updates):
    return {
        "content_type": "discussion",
        "boundary_cues_found": [{"sentence_index": 3, "phrase": "A new topic"}],
        "cue_reliability": "reliable",
        "fallback_required": False,
        "fallback_reason": "Clear transition",
        "expected_segments": {"min": 1, "max": 2},
        **updates,
    }


def routed(**updates):
    return direct(**{
        "fallback_required": True,
        "structural_pattern": [{"phase": "discussion", "description": "Exchange ideas"}],
        "boundary_signals": ["new topic"],
        "segment_duration_range": {"min_seconds": 60, "max_seconds": 120},
        **updates,
    })


@pytest.mark.parametrize("reliability", ["reliable", "uncertain", " UNCERTAIN "])
def test_direct_route_needs_one_call_and_no_quote_matching(reliability):
    client = ScriptedClient([direct(cue_reliability=reliability)])
    result = segment(document(), client)
    assert result.predicted_boundaries == [0, 3]
    assert result.metadata["mode"] == "cues_only"
    assert not result.fallback_used
    assert len(client.calls) == 1
    assert "unused on direct route" not in client.calls[0][0]


@pytest.mark.parametrize("record", [
    routed(),
    routed(fallback_required=False, cue_reliability="unreliable"),
])
def test_either_gate_condition_invokes_stage2(record):
    client = ScriptedClient([record, [{"start_sentence": 0}, {"start_sentence": 7}]])
    result = segment(document(), client)
    assert result.predicted_boundaries == [0, 7]
    assert result.metadata["mode"] == "cues_only_stage2"
    assert len(client.calls) == 2
    assert "CONTENT TYPE: spoken document" in client.calls[1][0]
    assert "A new topic" not in client.calls[1][0]


def test_direct_indices_are_filtered_without_adjacent_merge():
    record = direct(boundary_cues_found=[
        {"sentence_index": -1}, {"sentence_index": 0}, {"sentence_index": 2},
        {"sentence_index": 2}, {"sentence_index": 3}, {"sentence_index": 10},
        {"sentence_index": "6"},
    ])
    result = segment(document(), ScriptedClient([record]))
    assert result.predicted_boundaries == [0, 2, 3]


def test_zero_cues_stays_one_segment_even_in_long_document():
    result = segment(document(500), ScriptedClient([direct(boundary_cues_found=[])]))
    assert result.predicted_boundaries == [0]
    assert result.metadata["mode"] == "cues_only"


def test_guidance_omission_requires_literal_false_and_valid_reliability():
    for record in [
        direct(fallback_required="false"),
        direct(fallback_required=None),
        direct(cue_reliability="other"),
        direct(fallback_required=True),
    ]:
        with pytest.raises(ValueError, match="omitted structural fields"):
            parse_blueprint(record)


def test_schema_feedback_retry_retains_valid_cue_indices():
    client = ScriptedClient([{}, direct()])
    result = segment(document(), client)
    assert result.predicted_boundaries == [0, 3]
    assert result.blueprint._boundary_anchors == [3]
    assert len(client.calls) == 2
    assert client.calls[1][0].startswith(client.calls[0][0])
    assert "Your previous response was not valid JSON" in client.calls[1][0]
    assert client.schema_errors == ["Missing required routed structural fields"]


def test_schema_failure_uses_internal_emergency_recovery():
    client = ScriptedClient([{}, {}, [{"start_sentence": 0}, {"start_sentence": 7}]])
    result = segment(document(), client)
    assert result.fallback_used
    assert result.blueprint is None
    assert result.predicted_boundaries == [0, 7]
    assert client.calls[2][0].startswith("Segment the following spoken transcript")


def test_stage2_exception_keeps_start_only_outcome(caplog):
    client = ScriptedClient([routed(), RuntimeError("synthetic transport failure")])
    result = segment(document(), client)
    assert result.predicted_boundaries == [0]
    assert not result.fallback_used
    assert result.metadata["mode"] == "cues_only_stage2"
    assert result.metadata["generation_error"] == "RuntimeError: synthetic transport failure"
    assert result.metadata["window_errors"] == [
        "Guided segmentation failed for window in doc synthetic: RuntimeError: synthetic transport failure"
    ]
    assert "Guided segmentation failed for window" in caplog.text


def test_stage2_merge_is_transitive_and_uses_upper_median():
    predictions = [SegmentPrediction(start_sentence=index) for index in [9, 0, 2, 4]]
    assert [p.start_sentence for p in deduplicate_predictions(predictions)] == [2, 9]
    client = ScriptedClient([routed(), [{"start_sentence": i} for i in [0, 2, 4, 9]]])
    assert segment(document(), client).predicted_boundaries == [2, 9]


def test_nonempty_stage2_preserves_unclipped_no_inserted_zero_convention():
    client = ScriptedClient([routed(), [{"start_sentence": 4}, {"start_sentence": 90}]])
    assert segment(document(), client).predicted_boundaries == [4, 90]


def test_stage2_parser_wrappers_and_string_conversion():
    parsed = parse_predictions({"segments": [
        {"start_sentence": "3", "title": 42, "phase": None},
    ]})
    assert [p.model_dump() for p in parsed] == [
        {"start_sentence": 3, "title": "42", "phase": "None"},
    ]
    assert parse_predictions({"start_sentence": "3"})[0].start_sentence == 3


@pytest.mark.parametrize("response", [
    None, False, 3, "unable to segment", {}, {"error": "model refused"},
    {"segments": None}, {"segments": "not an array"},
    {"segments": {"start_sentence": 3}}, [{"title": "Next topic"}],
    [{"start_sentence": None}], ["not an object"],
    [{"start_sentence": 0}, {}], [{"start_sentence": 0}, "invalid"],
])
def test_malformed_stage2_outputs_retain_structured_failure(response):
    with pytest.raises(ValueError, match="Stage-2"):
        parse_predictions(response)
    client = ScriptedClient([routed(), response])
    result = segment(document(), client)
    assert result.predicted_boundaries == [0]
    assert result.metadata["generation_error"].startswith("ValueError: Stage-2")
    assert len(result.metadata["window_errors"]) == 1
    assert len(client.calls) == 2


@pytest.mark.parametrize("response", [[], {"segments": []}])
def test_explicit_empty_stage2_array_is_valid_start_only_output(response):
    result = segment(document(), ScriptedClient([routed(), response]))
    assert result.predicted_boundaries == [0]
    assert "generation_error" not in result.metadata
    assert "window_errors" not in result.metadata


@pytest.mark.parametrize("setting", ["error_level", "no_propagation", "disabled"])
def test_stage2_failure_metadata_does_not_depend_on_logging(setting):
    logger = logging.getLogger("cgs.pipeline")
    original = logger.level, logger.propagate, logger.disabled
    try:
        if setting == "error_level":
            logger.setLevel(logging.ERROR)
        elif setting == "no_propagation":
            logger.propagate = False
        else:
            logger.disabled = True
        result = segment(document(), ScriptedClient([routed(), RuntimeError("failed")]))
    finally:
        logger.setLevel(original[0])
        logger.propagate, logger.disabled = original[1:]
    assert result.metadata["generation_error"] == "RuntimeError: failed"
    assert result.metadata["window_errors"]


def test_stage2_records_truncation_without_changing_decoded_boundaries():
    class TruncatedClient(ScriptedClient):
        def generate(self, prompt, temperature=.3, **kwargs):
            result = super().generate(prompt, temperature, **kwargs)
            if len(self.calls) == 2:
                self.calls[-1] = {"generation_error": "Output truncated: finish_reason=length"}
            return result

    client = TruncatedClient([routed(), [{"start_sentence": 4}, {"start_sentence": 90}]])
    result = segment(document(), client)
    assert result.predicted_boundaries == [4, 90]
    assert result.metadata["generation_error"] == "Output truncated: finish_reason=length"
    assert len(result.metadata["window_errors"]) == 1
    assert len(client.calls) == 2


def test_stage2_does_not_reuse_earlier_call_errors():
    class RecoveredClient(ScriptedClient):
        def generate(self, prompt, temperature=.3, **kwargs):
            self.calls.append({"generation_error": "Earlier response was truncated"})
            return super().generate(prompt, temperature, **kwargs)

    client = RecoveredClient([routed(), [{"start_sentence": 0}, {"start_sentence": 7}]])
    result = segment(document(), client)
    assert result.predicted_boundaries == [0, 7]
    assert "generation_error" not in result.metadata


def test_stage2_ignores_prior_record_when_client_adds_no_call_record():
    class UnrecordedClient:
        calls = [{"generation_error": "Earlier response was truncated"}]

        def generate(self, prompt, temperature=.3, **kwargs):
            return [{"start_sentence": 0}, {"start_sentence": 7}]

    result = segment_with_blueprint(document(), UnrecordedClient(), parse_blueprint(routed()))
    assert result.predicted_boundaries == [0, 7]
    assert "generation_error" not in result.metadata


def test_stage1_and_stage2_temperature_are_separate():
    client = ScriptedClient([routed(), []])
    segment(document(), client, temperature=.2, stage1_temperature=.4)
    assert [call[1] for call in client.calls] == [.4, .2]


def test_blueprint_count_defaults_and_prompt_are_unchanged():
    blueprint = parse_blueprint(routed(expected_segments={"min": 0, "max": 0}))
    assert (blueprint.expected_segments.min, blueprint.expected_segments.max) == (3, 10)
    prompt = build_stage2_prompt(document(), blueprint)
    assert "EXPECTED SEGMENTS: 3 to 10" in prompt
    assert "SEGMENT DURATION: 60.0s to 120.0s\n\n\n\nTRANSCRIPT" in prompt


def test_control_flow_exceptions_are_never_converted_to_predictions():
    class UnresolvedCall(BaseException):
        pass
    with pytest.raises(UnresolvedCall):
        segment(document(), ScriptedClient([UnresolvedCall("no receipt")]))


@pytest.mark.parametrize("n,duration", [(0, None), (10, None), (2000, None), (500, 9000.)])
def test_emergency_windows_cover_input_and_preserve_indices(n, duration):
    doc = document(n).model_copy(update={"duration_seconds": duration})
    windows = WindowManager().split_into_windows(doc)
    assert windows[0].start_idx == 0
    assert windows[-1].end_idx == n
    assert {i for window in windows for i in range(window.start_idx, window.end_idx)} == set(range(n))
    for window in windows:
        assert window.sentences == doc.sentences[window.start_idx:window.end_idx]


@pytest.mark.parametrize("name,digest", [
    ("stage1.txt", "4af87c2db948b9628615db28b20ed38455d087a5e1333ec56473be47583817eb"),
    ("stage2.txt", "ccec2d3183ca1f8507d5c180749e52beec11b8db6d69f88d4d14c1605ab82dee"),
    ("stage1_retry.txt", "0f3ae47e3436cda7a9f3b84b85dcea8248d1a6aa82a133b5d80e9697d25e9bad"),
    ("emergency.txt", "8b36c4895e5337757b45b620061e3ac9b46c064656f8fb68be0efee0cf142320"),
])
def test_released_prompt_bytes(name, digest):
    assert hashlib.sha256(files("cgs.prompts").joinpath(name).read_bytes()).hexdigest() == digest
