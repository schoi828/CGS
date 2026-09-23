"""YTSeg reference and released Whisper-Large transcript loaders."""
from __future__ import annotations

import json
from pathlib import Path

from cgs.models import Document


def load_ytseg(split="test", *, data_root="data", asr=False):
    split = {"dev": "validation", "val": "validation"}.get(split, split)
    path = Path(data_root) / "raw" / "ytseg" / f"{split}.json"
    records = json.loads(path.read_text())
    documents = []
    for record in records:
        transcript = record.get("text_wl" if asr else "text_ref", [])
        if asr:
            if not isinstance(transcript, list) or not transcript or not all(
                isinstance(sentence, str) and sentence.strip() for sentence in transcript
            ):
                raise ValueError(f"Invalid released ASR sentence grid: {record.get('video_id')}")
            sentences = [sentence.strip() for sentence in transcript]
        elif isinstance(transcript, list):
            sentences = [sentence.strip() for sentence in transcript if sentence and sentence.strip()]
        elif isinstance(transcript, str):
            sentences = [sentence.strip() for sentence in transcript.split("\n") if sentence.strip()]
        else:
            sentences = []
        binary = record.get("target_binary_wl" if asr else "target_binary_ref", "").lstrip("|=")
        if asr and (len(binary) != len(sentences) or set(binary) - {"0", "1"}):
            raise ValueError(f"ASR targets do not match sentence grid: {record.get('video_id')}")
        boundaries = [i for i, value in enumerate(binary) if value == "1"]
        if boundaries and boundaries[0] != 0:
            boundaries.insert(0, 0)
        titles = record.get("chapter_titles", [])
        if isinstance(titles, str):
            titles = [title.strip() for title in titles.split(",")]
        metadata = {
            "speaker_category": record.get("speaker_category", ""),
            "num_speakers": record.get("num_speakers"),
            "channel_id": record.get("channel_id", ""),
        }
        if asr:
            metadata["condition"] = "released_whisper_large"
        documents.append(Document(
            id=record.get("video_id", ""), sentences=sentences,
            gt_boundaries=boundaries, gt_titles=titles if isinstance(titles, list) else [],
            duration_seconds=float(record["duration"]) if record.get("duration") else None,
            metadata=metadata,
        ))
    return documents
