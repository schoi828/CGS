"""Empty-grid validation with synthetic transcripts; no model or audio calls."""
import json

import pytest

from cgs.asr import EmptyASRGridError, build_asr_dataset, load_asr_dataset, project_doc
from cgs.cli import main
from cgs.datasets import load_documents
from cgs.evaluation import evaluate_records
from cgs.models import Document
from cgs.pipeline import segment
from cgs.providers import ReplayClient


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture(params=[[], [{"start": 10, "end": 11, "text": "Outside the document."}]])
def unusable_segments(request):
    return request.param


def test_projection_rejects_absent_or_nonoverlapping_chunks(unusable_segments):
    with pytest.raises(EmptyASRGridError, match="no chunks"):
        project_doc(
            {"doc_span_s": [0, 6], "boundary_times_s": [0, 3]},
            {"segments": unusable_segments}, ["First", "Second"],
        )


def test_asr_builder_preserves_failed_document_and_blocks_partial_load(tmp_path, unusable_segments):
    topics = {
        str(topic): {
            "topic_start_s": topic * 3, "topic_end_s": topic * 3 + 3,
            "transcripts": [
                {"contents": f"Synthetic sentence {i}.", "speaker": "A", "start_s": i, "end_s": i + 1}
                for i in range(topic * 3, topic * 3 + 3)
            ],
        }
        for topic in range(2)
    }
    meeting = {"topics": topics, "metadata": {"meeting_start_s": 0, "meeting_end_s": 6}}
    write_json(tmp_path / "raw/tcr/data/ICSI.json", {
        "ICSI": {"w_topics_failed": meeting, "w_topics_valid": meeting},
    })
    failed_path = tmp_path / "raw/audio/asr/icsi/failed.asr.json"
    write_json(failed_path, {"segments": unusable_segments})
    original_transcript = failed_path.read_bytes()
    write_json(tmp_path / "raw/audio/asr/icsi/valid.asr.json", {
        "segments": [{"start": 0, "end": 3, "text": " "}, {"start": 3, "end": 6, "text": "Second."}],
    })

    condition = build_asr_dataset("icsi", data_root=tmp_path)

    assert condition["n_eval_docs_expected"] == 2
    assert condition["n_docs_built"] == 1
    assert [row["doc_id"] for row in condition["docs"]] == ["w_topics_valid"]
    failure, = condition["waiting"]
    assert failure["doc_id"] == "w_topics_failed"
    assert failure["meeting_id"] == "failed"
    assert failure["asr_json"] == str(failed_path)
    assert "no chunks" in failure["reason"]
    assert failed_path.read_bytes() == original_transcript
    assert [unit["text"] for unit in condition["docs"][0]["units"]] == ["", "Second."]
    assert condition["docs"][0]["gt_boundaries"] == [0, 1]
    processed_path = tmp_path / "condition.json"
    write_json(processed_path, condition)
    with pytest.raises(ValueError, match="incomplete"):
        load_asr_dataset(processed_path, expected_name="icsi_asr")


def test_prepared_asr_rejects_empty_grid_even_when_declared_complete(tmp_path):
    path = tmp_path / "asr.json"
    write_json(path, {
        "dataset_name": "icsi_asr", "n_eval_docs_expected": 1,
        "waiting": [], "docs": [{"doc_id": "empty-meeting", "units": [], "gt_boundaries": [0]}],
    })
    with pytest.raises(ValueError, match="empty-meeting.*at least one chunk"):
        load_asr_dataset(path, expected_name="icsi_asr")


@pytest.mark.parametrize("identity_field", ["id", "doc_id"])
def test_json_document_rejects_empty_grid(tmp_path, identity_field):
    path = tmp_path / "document.json"
    write_json(path, {identity_field: "empty-document", "sentences": [], "gt_boundaries": [0]})
    with pytest.raises(ValueError, match="empty-document.*at least one sentence"):
        load_documents(path)


@pytest.mark.parametrize("command", ["segment", "experiment"])
def test_cli_rejects_empty_grid_before_provider_setup(tmp_path, monkeypatch, capsys, command):
    import cgs.cli

    def forbidden(*args):
        raise AssertionError("Invalid inputs must not initialize a provider")

    monkeypatch.setattr(cgs.cli, "_factory", forbidden)
    path = tmp_path / "empty.json"
    write_json(path, {"id": "empty-document", "sentences": [], "gt_boundaries": [0]})
    output = tmp_path / "result.jsonl"
    assert main([command, "--input", str(path), "--output", str(output)]) == 2
    assert "empty-document" in capsys.readouterr().err
    assert not output.exists()


def test_direct_segmentation_rejects_empty_grid_before_call():
    class ForbiddenClient:
        def generate(self, *args, **kwargs):
            raise AssertionError("Empty input must not reach the provider")

    with pytest.raises(ValueError, match="empty-document"):
        segment(Document(id="empty-document", sentences=[]), ForbiddenClient())


@pytest.mark.parametrize("with_documents", [False, True])
def test_evaluation_rejects_empty_grid_before_scoring(monkeypatch, with_documents):
    import cgs.evaluation

    def forbidden(*args):
        raise AssertionError("Empty input must not receive segmentation metrics")

    monkeypatch.setattr(cgs.evaluation, "evaluate_document", forbidden)
    rows = [{"doc_id": "empty-document", "n_sentences": 0, "gt_boundaries": [0], "predicted_boundaries": [0]}]
    documents = [Document(id="empty-document", sentences=[], gt_boundaries=[0])] if with_documents else None
    with pytest.raises(ValueError, match="empty-document.*at least one sentence"):
        evaluate_records(rows, documents=documents)


def test_empty_text_chunks_keep_their_indices_and_remain_evaluable(tmp_path):
    projected = project_doc(
        {"doc_span_s": [0, 6], "boundary_times_s": [0, 3]},
        {"segments": [{"start": 0, "end": 3, "text": " "}, {"start": 3, "end": 6, "text": ""}]},
        ["First", "Second"],
    )
    assert [unit["text"] for unit in projected["units"]] == ["", ""]
    assert projected["n_empty_text_units"] == 2
    assert projected["gt_boundaries"] == [0, 1]
    asr_path = tmp_path / "asr.json"
    write_json(asr_path, {"dataset_name": "icsi_asr", "waiting": [], "docs": [{"doc_id": "chunks", **projected}]})
    asr_doc, = load_asr_dataset(asr_path, expected_name="icsi_asr")
    document_path = tmp_path / "document.json"
    write_json(document_path, {"id": "chunks", "sentences": asr_doc.sentences, "gt_boundaries": [0, 1]})
    document, = load_documents(document_path)
    assert document.sentences == ["", ""]
    client = ReplayClient([{
        "content_type": "synthetic", "cue_reliability": "reliable", "fallback_required": False,
        "boundary_cues_found": [], "expected_segments": {"min": 1, "max": 1},
    }])
    result = segment(document, client)
    assert len(client.calls) == 1
    rows = evaluate_records([{
        "doc_id": document.id, "n_sentences": 2, "gt_boundaries": document.gt_boundaries,
        "predicted_boundaries": result.predicted_boundaries,
    }])
    assert rows[0]["n_sentences"] == 2
