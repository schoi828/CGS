"""ASR transcription and topic-boundary timestamp projection.

Input units remain native Whisper chunks. Reference boundaries map to the
first retained chunk starting at or after each topic boundary timestamp.
"""
from __future__ import annotations

from bisect import bisect_left
import json
from pathlib import Path
import wave

from cgs.models import Document
from cgs.datasets import get_eval_ids, load_dataset
from cgs.datasets.ami import _strip_functional
from cgs.datasets.tcr import SUBCORPUS_MAP


class EmptyASRGridError(ValueError):
    """An ASR transcript has no chunks in the annotated document span."""


def wav_duration_s(path: Path) -> float | None:
    """Duration of a PCM wav if present and complete, else None."""
    try:
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return None

def project_ami(data_root="data") -> dict:
    data_root = Path(data_root)
    eval_ids = get_eval_ids("ami", data_root=data_root)
    loader_docs = {d.id: d for d in load_dataset("ami", split="test", data_root=data_root)}
    assert set(loader_docs) == set(eval_ids)

    rows = {}
    for doc_id in sorted(eval_ids):
        raw = json.loads(((data_root / "raw" / "ami") / f"{doc_id}.json").read_text())
        topics = _strip_functional(raw)

        sentences: list[str] = []
        boundary_times: list[dict] = []
        da_times: list[tuple[float, float] | None] = []
        problems: list[str] = []

        for topic in topics:
            das = topic.get("dialogueacts", [])
            if not das:
                continue
            b_idx = len(sentences)
            b_time = None
            for da in das:
                text = da.get("text", "").strip()
                if not text:
                    continue
                speaker = da.get("speaker", "")
                sentences.append(f"{speaker}: {text}" if speaker else text)
                try:
                    st, en = float(da.get("starttime", "")), float(da.get("endtime", ""))
                    da_times.append((st, en))
                except (TypeError, ValueError):
                    da_times.append(None)
                    problems.append(f"unparseable DA time at sentence {len(sentences)-1}")
                if b_time is None and da_times[-1] is not None:
                    b_time = da_times[-1][0]
            if b_idx < len(sentences):  # topic contributed sentences
                boundary_times.append({
                    "sentence_idx": b_idx,
                    "time_s": b_time,
                    "topic": str(topic.get("topic", "")),
                })

        d = loader_docs[doc_id]
        assert len(sentences) == len(d.sentences), doc_id
        assert [b["sentence_idx"] for b in boundary_times] == list(d.gt_boundaries), doc_id

        timed = [t for t in da_times if t is not None]
        n_missing_bt = sum(1 for b in boundary_times if b["time_s"] is None)
        if not timed:
            problems.append("no parseable DA times at all")

        bt_vals = [b["time_s"] for b in boundary_times if b["time_s"] is not None]
        n_nonmono = sum(1 for a, b in zip(bt_vals, bt_vals[1:]) if b <= a)

        span = None
        if timed:
            span = [min(t[0] for t in timed), max(t[1] for t in timed)]

        audio = data_root / f"raw/audio/ami/{doc_id}.Mix-Headset.wav"
        adur = wav_duration_s(audio)
        if adur is not None and span is not None and span[1] > adur + 1.0:
            problems.append(f"doc span end {span[1]:.1f}s exceeds audio {adur:.1f}s")

        rows[doc_id] = {
            "n_sentences": len(sentences),
            "n_boundaries": len(boundary_times),
            "n_boundaries_with_time": len(boundary_times) - n_missing_bt,
            "n_das_without_time": sum(1 for t in da_times if t is None),
            "doc_span_s": span,
            "audio_duration_s": adur,
            "n_nonmonotonic_boundary_steps": n_nonmono,
            "boundary_times_s": [b["time_s"] for b in boundary_times],
            "covered": bool(span is not None and n_missing_bt == 0),
            "problems": problems,
        }
    return rows

def project_icsi(data_root="data") -> dict:
    data_root = Path(data_root)
    eval_ids = get_eval_ids("icsi", data_root=data_root)
    loader_docs = {d.id: d for d in load_dataset("icsi", split="test", data_root=data_root)}
    assert set(loader_docs) == set(eval_ids)

    json_filename, top_key = SUBCORPUS_MAP["icsi"]
    raw = json.load(open((data_root / "raw" / "tcr" / "data") / json_filename))[top_key]

    rows = {}
    for doc_id in sorted(eval_ids):
        meeting_data = raw[doc_id]
        topics_dict = meeting_data.get("topics", {})

        sentences: list[str] = []
        boundary_times: list[dict] = []
        line_times: list[tuple[float, float] | None] = []
        problems: list[str] = []

        for topic_name, topic_data in topics_dict.items():
            transcripts = topic_data.get("transcripts", [])
            if not transcripts:
                continue
            b_idx = len(sentences)
            tstart = topic_data.get("topic_start_s")
            tend = topic_data.get("topic_end_s")
            first_line_start = None
            for line in transcripts:
                content = line.get("contents", "").strip()
                if not content:
                    continue
                sentences.append(
                    f"{line['speaker']}: {content}" if line.get("speaker") else content)
                try:
                    st, en = float(line["start_s"]), float(line["end_s"])
                    line_times.append((st, en))
                except (TypeError, ValueError, KeyError):
                    line_times.append(None)
                    problems.append(f"unparseable line time at sentence {len(sentences)-1}")
                if first_line_start is None and line_times[-1] is not None:
                    first_line_start = line_times[-1][0]
            if b_idx < len(sentences):
                t = None
                try:
                    t = float(tstart)
                except (TypeError, ValueError):
                    problems.append(f"topic '{topic_name}' has no parseable topic_start_s")
                boundary_times.append({
                    "sentence_idx": b_idx,
                    "time_s": t,
                    "first_line_start_s": first_line_start,
                    "topic_end_s": float(tend) if tend is not None else None,
                    "topic": topic_name,
                })

        d = loader_docs[doc_id]
        assert len(sentences) == len(d.sentences), doc_id
        assert [b["sentence_idx"] for b in boundary_times] == list(d.gt_boundaries), doc_id

        n_missing_bt = sum(1 for b in boundary_times if b["time_s"] is None)
        bt_vals = [b["time_s"] for b in boundary_times if b["time_s"] is not None]
        n_nonmono = sum(1 for a, b in zip(bt_vals, bt_vals[1:]) if b <= a)
        # |topic_start_s - first kept line start| sanity gap
        gaps = [abs(b["time_s"] - b["first_line_start_s"]) for b in boundary_times
                if b["time_s"] is not None and b["first_line_start_s"] is not None]

        span = None
        timed = [t for t in line_times if t is not None]
        if timed:
            span = [min(t[0] for t in timed), max(t[1] for t in timed)]

        meeting = doc_id.removeprefix("w_topics_")
        audio = data_root / f"raw/audio/icsi/{meeting}.interaction.wav"
        adur = wav_duration_s(audio)
        if adur is not None and span is not None and span[1] > adur + 1.0:
            problems.append(f"doc span end {span[1]:.1f}s exceeds audio {adur:.1f}s")

        rows[doc_id] = {
            "meeting_id": meeting,
            "n_sentences": len(sentences),
            "n_boundaries": len(boundary_times),
            "n_boundaries_with_time": len(boundary_times) - n_missing_bt,
            "n_lines_without_time": sum(1 for t in line_times if t is None),
            "doc_span_s": span,
            "audio_duration_s": adur,
            "n_nonmonotonic_boundary_steps": n_nonmono,
            "max_topicstart_vs_firstline_gap_s": max(gaps) if gaps else None,
            "boundary_times_s": [b["time_s"] for b in boundary_times],
            "covered": bool(span is not None and n_missing_bt == 0),
            "problems": problems,
        }
    return rows

def project_doc(
    cov_row: dict,
    asr_payload: dict,
    gt_titles: list[str],
) -> dict:
    """Keep ASR chunks overlapping the document span and map topic boundaries.

    The first segment starts at chunk zero. Later boundaries map to the
    first retained chunk whose start timestamp is at or after the boundary.
    """
    doc_start_s, doc_end_s = cov_row["doc_span_s"]
    boundary_times = cov_row["boundary_times_s"]
    assert len(boundary_times) == len(gt_titles), "titles/boundary-times misaligned"

    # Retain native ASR chunks overlapping the document span.
    units: list[dict] = []
    n_empty_text = 0
    for seg_idx, seg in enumerate(asr_payload["segments"]):
        if seg["end"] > doc_start_s and seg["start"] < doc_end_s:
            text = seg["text"].strip()
            if not text:
                n_empty_text += 1
            units.append(
                {
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": text,
                    "src_seg_idx": seg_idx,
                }
            )
    if not units:
        reason = ("ASR transcript contains no chunks" if not asr_payload["segments"]
                  else "ASR transcript has no chunks overlapping the annotated document span")
        raise EmptyASRGridError(reason)
    starts = [u["start"] for u in units]
    # faster-whisper emits segments in order; the projection rule requires it.
    assert all(a <= b for a, b in zip(starts, starts[1:])), "non-monotonic unit starts"

    # Map ground-truth timestamps to retained chunk indices.
    projected: list[int] = [0]  # The first segment starts at chunk zero.
    titles: list[str] = [gt_titles[0]]
    collapsed: list[dict] = []
    dropped: list[dict] = []
    for gold_j, t in enumerate(boundary_times[1:], start=1):
        idx = bisect_left(starts, t)  # FIRST kept unit with start >= t
        if idx >= len(units):
            dropped.append({"gold_boundary_idx": gold_j, "time_s": t})
            continue
        if idx <= projected[-1]:
            # Two (or more) boundaries map to one unit -> collapse to one.
            collapsed.append(
                {"gold_boundary_idx": gold_j, "time_s": t, "unit_idx": idx}
            )
            titles[-1] = f"{titles[-1]} / {gt_titles[gold_j]}"
            continue
        projected.append(idx)
        titles.append(gt_titles[gold_j])

    assert projected[0] == 0
    assert all(a < b for a, b in zip(projected, projected[1:]))
    assert len(projected) + len(collapsed) + len(dropped) == len(boundary_times)

    return {
        "units": units,
        "gt_boundaries": projected,
        "gt_titles": titles,
        "projection": {
            "n_gold_boundaries": len(boundary_times),
            "n_projected": len(projected),
            "n_collapsed": len(collapsed),
            "n_dropped": len(dropped),
            "collapsed": collapsed,
            "dropped": dropped,
        },
        "n_empty_text_units": n_empty_text,
    }


TRANSCRIBE_KWARGS = {
    "language": "en", "beam_size": 5, "word_timestamps": True,
    "vad_filter": True, "condition_on_previous_text": False,
}


def transcribe_audio(audio_path, *, model=None, model_path="large-v3", device="cuda", device_index=0):
    """Transcribe one meeting; pass a reusable WhisperModel for multiple files."""
    if model is None:
        from faster_whisper import WhisperModel
        model = WhisperModel(str(model_path), device=device, device_index=device_index, compute_type="float16")
    segments, info = model.transcribe(str(audio_path), **TRANSCRIBE_KWARGS)
    rows = [{
        "start": round(segment.start, 3), "end": round(segment.end, 3),
        "text": segment.text, "avg_logprob": round(segment.avg_logprob, 4),
        "no_speech_prob": round(segment.no_speech_prob, 4),
        "temperature": segment.temperature,
        "compression_ratio": round(segment.compression_ratio, 4),
        "words": [{
            "start": round(word.start, 3), "end": round(word.end, 3),
            "word": word.word, "p": round(word.probability, 3),
        } for word in (segment.words or [])],
    } for segment in segments]
    return {
        "protocol": "asr_robustness_v1", "audio": str(audio_path),
        "model": str(model_path), "config": dict(TRANSCRIBE_KWARGS),
        "duration_s": round(info.duration, 2), "n_segments": len(rows), "segments": rows,
    }


def build_asr_dataset(corpus, *, data_root="data", transcript_dir=None):
    """Build an AMI/ICSI condition, retaining unusable transcripts in waiting."""
    if corpus not in ("ami", "icsi"):
        raise ValueError("Timestamp projection supports ami or icsi")
    root = Path(data_root)
    coverage = (project_ami if corpus == "ami" else project_icsi)(root)
    source = Path(transcript_dir) if transcript_dir else root / "raw" / "audio" / "asr" / corpus
    documents = load_dataset(corpus, data_root=root)
    rows, missing, waiting = [], [], []
    for document in documents:
        timing = coverage[document.id]
        if not timing["covered"]:
            raise ValueError(f"Missing reference timestamps for {document.id}")
        meeting = document.id if corpus == "ami" else timing["meeting_id"]
        path = source / f"{meeting}.asr.json"
        if not path.exists():
            missing.append(document.id)
            continue
        transcript = json.loads(path.read_text())
        try:
            projected = project_doc(timing, transcript, document.gt_titles)
        except EmptyASRGridError as exc:
            waiting.append({
                "doc_id": document.id, "meeting_id": meeting,
                "asr_json": str(path), "reason": str(exc),
            })
            continue
        rows.append({
            "doc_id": document.id, "meeting_id": meeting, "asr_json": str(path),
            "duration_seconds": round(timing["doc_span_s"][1] - timing["doc_span_s"][0], 3),
            "manual_n_sentences": document.n_sentences, "manual_n_segments": document.n_segments,
            **projected,
        })
    if missing:
        raise FileNotFoundError(f"{len(missing)} transcripts are missing; first: {missing[0]}")
    return {
        "dataset_name": f"{corpus}_asr", "protocol": "asr_robustness_v1",
        "condition": "asr_diarization_free_no_speaker_prefix",
        "n_eval_docs_expected": len(documents), "n_docs_built": len(rows),
        "waiting": waiting, "docs": rows,
    }


def load_asr_dataset(path, *, expected_name=None):
    payload = json.loads(Path(path).read_text())
    if expected_name is not None and payload.get("dataset_name") != expected_name:
        raise ValueError("ASR dataset name does not match the requested condition")
    if payload.get("waiting"):
        raise ValueError("ASR dataset is incomplete; missing or unusable transcripts must be supplied")
    rows = payload["docs"]
    if payload.get("n_eval_docs_expected", len(rows)) != len(rows):
        raise ValueError("ASR dataset row count differs from its declared evaluation roster")
    for row in rows:
        if not row["units"]:
            raise ValueError(f"{row['doc_id']}: ASR sentence grid must contain at least one chunk")
    return [Document(
        id=row["doc_id"], sentences=[unit["text"] for unit in row["units"]],
        gt_boundaries=list(row["gt_boundaries"]), gt_titles=list(row.get("gt_titles", [])),
        duration_seconds=row.get("duration_seconds"),
        metadata={
            "dataset": payload.get("dataset_name", "asr"),
            "condition": payload.get("condition"),
            "projection": row.get("projection", {}),
            "manual_n_sentences": row.get("manual_n_sentences"),
        },
    ) for row in rows]
