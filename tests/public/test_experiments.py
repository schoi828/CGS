"""Offline CGS experiment, recovery, concurrency and evaluation checks."""
from copy import deepcopy
import json
import logging
import threading
import time

import pytest

from cgs.aggregate import aggregate_records
from cgs.asr import project_doc
from cgs.datasets import load_documents
from cgs.evaluation import evaluate_records
from cgs.experiment import run_experiment
from cgs.models import Document, SegmentPrediction, SegmentationResult
from cgs.providers import ReplayClient


def doc(identity="example", dataset="a"):
    return Document(
        id=identity, sentences=[f"Sentence {i} about topic discussion." for i in range(16)],
        gt_boundaries=[0, 8], gt_titles=["SECRET_REFERENCE_TITLE", "Secret second title"],
        metadata={"dataset": dataset, "secret": "MUST_NOT_REACH_PROMPT"},
    )


def stage1(fallback=False):
    response = {
        "content_type": "meeting", "cue_reliability": "unreliable" if fallback else "reliable",
        "fallback_required": fallback, "fallback_reason": "synthetic reason",
        "expected_segments": {"min": 1, "max": 3},
        "boundary_cues_found": [{"sentence_index": 4, "phrase": "Sentence 4"}],
    }
    if fallback:
        response.update(
            structural_pattern=[{"phase": "discussion", "description": "Topic discussion"}],
            boundary_signals=["New topic"], segment_duration_range={"min_seconds": 60, "max_seconds": 120},
        )
    return response


class FakeClient:
    model = "fake"
    configuration = {"provider": "test", "model": "fake"}

    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.schema_errors = []
        self.parsed_stage1 = None

    def seed_calls(self, calls):
        assert not self.calls
        self.calls.extend(deepcopy(calls))

    def _next(self, prompt, kwargs):
        self.calls.append({
            "prompt": prompt, "kwargs": kwargs, "input_tokens": 10,
            "output_tokens": 3, "usage_complete": True,
        })
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return deepcopy(response)

    def generate(self, prompt, **kwargs):
        return self._next(prompt, kwargs)

    def generate_text(self, prompt, **kwargs):
        return self._next(prompt, kwargs)


def boundaries(*values):
    return [{"start_sentence": value, "title": "topic", "phase": ""} for value in values]


@pytest.mark.parametrize("declaration", [
    {}, {"model": "fake"}, {"configuration": FakeClient.configuration},
    {"model": "fake", "configuration": {}},
])
def test_factory_requires_provenance_before_construction(declaration):
    def forbidden(*args):
        raise AssertionError("An undeclared factory must not be constructed")

    with pytest.raises(ValueError, match="explicit model and configuration"):
        run_experiment([doc()], client_factory=forbidden, **declaration)


def test_factory_provenance_is_saved_and_checked_before_resume():
    client = FakeClient([stage1()])
    row = run_experiment(
        [doc()], client_factory=lambda *args: client,
        model=client.model, configuration=client.configuration,
    )[0]
    assert row["model"] == "fake"
    assert row["configuration"]["provider_configuration"] == client.configuration

    def forbidden(*args):
        raise AssertionError("Saved outcomes must be checked before client construction")

    resumed = run_experiment(
        [doc()], client_factory=forbidden, model="fake",
        configuration=client.configuration, previous_records=[row],
    )
    assert resumed == [row]
    for model, configuration in (
        ("another-model", {**client.configuration, "model": "another-model"}),
        ("fake", {**client.configuration, "provider": "another-provider"}),
    ):
        with pytest.raises(ValueError, match="resume config_sha256 differs"):
            run_experiment([doc()], client_factory=forbidden, model=model,
                           configuration=configuration, previous_records=[row])


@pytest.mark.parametrize("mismatch", ["model", "configuration", "missing_configuration"])
def test_factory_client_must_match_declaration_before_calls(mismatch):
    client = FakeClient([stage1()])
    declared = dict(client.configuration)
    if mismatch == "model":
        client.model = "another-model"
    elif mismatch == "configuration":
        client.configuration = {**declared, "provider": "another-provider"}
    else:
        client.configuration = None
    with pytest.raises(ValueError, match="Factory client"):
        run_experiment([doc()], client_factory=lambda *args: client,
                       model="fake", configuration=declared)
    assert client.calls == []


def test_replay_factory_accepts_response_map_hash_and_checks_parser():
    client = ReplayClient([stage1()], model="saved-model")
    configuration = {**client.configuration, "responses_sha256": "synthetic-map-digest"}
    row = run_experiment([doc()], client_factory=lambda *args: client,
                         model=client.model, configuration=configuration)[0]
    assert row["n_calls"] == 1
    other = ReplayClient([stage1()], model="saved-model", parser="oss")
    with pytest.raises(ValueError, match="Factory client configuration differs"):
        run_experiment([doc()], client_factory=lambda *args: other,
                       model=other.model, configuration=configuration)
    assert other.calls == []


@pytest.mark.parametrize("logging_policy", ["error_level", "no_propagation", "disabled"])
def test_stage2_failure_retries_independently_of_logging(monkeypatch, logging_policy):
    logger = logging.getLogger("cgs.pipeline")
    previous_level = logger.level
    try:
        if logging_policy == "error_level":
            logger.setLevel(logging.ERROR)
        elif logging_policy == "no_propagation":
            monkeypatch.setattr(logger, "propagate", False)
        else:
            monkeypatch.setattr(logger, "disabled", True)
        client = FakeClient([stage1(True), {"unexpected": "output"}, stage1()])
        row = run_experiment([doc()], client=client, max_pipeline_attempts=2)[0]
    finally:
        logger.setLevel(previous_level)
    assert [attempt["execution_failure"] for attempt in row["attempts"]] == [True, False]
    assert row["attempts"][0]["error"]
    assert row["attempts"][0]["window_errors"]
    assert not row["execution_failure"]
    assert row["predicted_boundaries"] == [0, 4]
    assert (row["n_calls"], row["input_tokens"], row["output_tokens"]) == (3, 30, 9)


def test_resumed_stage2_failure_retains_usage_and_cost(monkeypatch):
    monkeypatch.setattr(logging.getLogger("cgs.pipeline"), "disabled", True)
    failed = run_experiment([doc()], client=FakeClient([stage1(True), {"unexpected": "output"}]))[0]
    assert failed["execution_failure"]
    recovered = run_experiment(
        [doc()], client=FakeClient([stage1()]), previous_records=[failed], retry_failed=True,
    )[0]
    assert not recovered["execution_failure"]
    assert (recovered["n_calls"], recovered["input_tokens"], recovered["output_tokens"]) == (3, 30, 9)
    assert [attempt["first_call"] for attempt in recovered["attempts"]] == [0, 2]
    assert [attempt["n_calls"] for attempt in recovered["attempts"]] == [2, 1]
    summary = aggregate_records([recovered], prices={
        "fake": {"input_per_million": 1, "output_per_million": 2, "basis": "synthetic"},
    })
    assert summary["by_model"][0]["macro"]["api_cost_per_document"] == pytest.approx(48 / 1_000_000)


def test_empty_document_grid_is_rejected_before_any_client_construction():
    def forbidden(*args):
        raise AssertionError("All input grids must be validated before inference")

    empty = Document(id="empty", sentences=[], gt_boundaries=[])
    with pytest.raises(ValueError, match="Empty sentence grid.*empty"):
        run_experiment([doc(), empty], client_factory=forbidden,
                       model="fake", configuration=FakeClient.configuration)


def test_cgs_routes_and_no_reference_leak():
    for fallback in (False, True):
        client = FakeClient([stage1(fallback), boundaries(0, 8)])
        row = run_experiment([doc()], client=client)[0]
        assert row["routed"] == fallback
        assert row["n_calls"] == (2 if fallback else 1)
        assert row["predicted_boundaries"] == ([0, 8] if fallback else [0, 4])
        for call in client.calls:
            assert "SECRET_REFERENCE_TITLE" not in call["prompt"]
            assert "MUST_NOT_REACH_PROMPT" not in call["prompt"]


def test_resume_and_bounded_failure_retry(monkeypatch):
    from cgs import experiment

    def fail_once(document, client, **kwargs):
        response = client.generate("synthetic", temperature=0.3)
        return SegmentationResult(
            doc_id=document.id, predictions=[SegmentPrediction(start_sentence=0)],
            predicted_boundaries=[0], fallback_used=response == "failed",
        )

    monkeypatch.setattr(experiment.pipeline, "segment", fail_once)
    client = FakeClient(["failed", "ok"])
    result = run_experiment([doc()], client=client, max_pipeline_attempts=3)[0]
    assert len(result["attempts"]) == 2 and result["input_tokens"] == 20
    assert result["recovery_attempts"] == 1 and not result["execution_failure"]
    prior_failure = run_experiment([doc()], client=FakeClient(["failed"]))[0]
    recovered = run_experiment(
        [doc()], client=FakeClient(["ok"]), previous_records=[prior_failure], retry_failed=True,
    )[0]
    assert recovered["n_calls"] == 2 and recovered["input_tokens"] == 20
    assert len(recovered["attempts"]) == 2

    def forbidden(*args):
        raise AssertionError("Completed documents must not initialize a provider")

    same = run_experiment(
        [doc()], model="fake", configuration=client.configuration,
        client_factory=forbidden, previous_records=[result],
    )
    assert same[0]["predicted_boundaries"] == result["predicted_boundaries"]
    original_hashes = experiment.method_source_hashes
    monkeypatch.setattr(experiment, "method_source_hashes", lambda method: {"synthetic_prompt": "changed"})
    with pytest.raises(ValueError, match="resume config_sha256"):
        run_experiment([doc()], model="fake", configuration=client.configuration,
                       client_factory=forbidden, previous_records=[result])
    monkeypatch.setattr(experiment, "method_source_hashes", original_hashes)
    changed = doc()
    changed.sentences[0] = "A different input grid"
    with pytest.raises(ValueError, match="resume"):
        run_experiment([changed], model="fake", configuration=client.configuration,
                       client_factory=forbidden, previous_records=[result])


def test_concurrent_fatal_stops_dispatch_and_checkpoints_inflight(monkeypatch):
    from cgs import experiment

    class Fatal(BaseException):
        pass

    barrier = threading.Barrier(2)
    started, retained = [], []

    def factory(dataset, identity):
        started.append(identity)
        return FakeClient([])

    def execute(document, client, **kwargs):
        barrier.wait(timeout=5)
        if document.id == "0":
            raise Fatal("unresolved paid request")
        time.sleep(0.05)
        return SegmentationResult(
            doc_id=document.id, predictions=[SegmentPrediction(start_sentence=0)],
            predicted_boundaries=[0],
        )

    monkeypatch.setattr(experiment.pipeline, "segment", execute)
    with pytest.raises(Fatal):
        run_experiment(
            [doc(str(i)) for i in range(6)], model="fake", client_factory=factory,
            configuration=FakeClient.configuration,
            concurrency=2, on_record=lambda row: retained.append(row["doc_id"]),
        )
    assert set(started) == {"0", "1"}
    assert retained == ["1"]


def test_balanced_aggregation_and_unknown_usage():
    rows = []
    for corpus, count, tokens in (("a", 3, 10), ("b", 1, 100)):
        for i in range(count):
            rows.append({
                "dataset": corpus, "doc_id": str(i), "method": "cgs", "model": "fake",
                "n_sentences": 16, "gt_boundaries": [0, 8],
                "predicted_boundaries": [0, 8] if corpus == "a" else [0],
                "input_tokens": tokens, "output_tokens": tokens * 2, "usage_complete": True,
            })
    result = aggregate_records(rows, prices={
        "fake": {"input_per_million": 1, "output_per_million": 5, "basis": "synthetic_list"},
    })
    macro = result["by_method"][0]["macro"]
    assert macro["input_tokens"] == 55 and macro["output_tokens"] == 110
    assert macro["api_cost_per_document"] == pytest.approx(605 / 1_000_000)
    rows[-1]["usage_complete"] = False
    rows[-1]["input_tokens"] = None
    result = aggregate_records(rows)
    assert result["by_method"][0]["macro"]["input_tokens"] is None
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_records(rows + [rows[0]])


def test_asr_projection_and_jsonl_grids(tmp_path):
    projected = project_doc(
        {"doc_span_s": [0, 10], "boundary_times_s": [0, 1.5, 1.8, 8]},
        {"segments": [{"start": i, "end": i + 1, "text": f" Chunk {i} "} for i in [0, 2, 4]]},
        ["start", "change", "nearby", "after end"],
    )
    assert projected["gt_boundaries"] == [0, 1]
    assert projected["projection"]["n_collapsed"] == 1
    assert projected["projection"]["n_dropped"] == 1
    path = tmp_path / "documents.jsonl"
    path.write_text(json.dumps({
        "dataset": "synthetic", "doc_id": "example", "sentences": ["one", "", "two"],
        "gt_boundaries": [0, 2],
    }) + "\n")
    loaded = load_documents(path)
    assert loaded[0].sentences == ["one", "", "two"]
    assert loaded[0].metadata["dataset"] == "synthetic"
