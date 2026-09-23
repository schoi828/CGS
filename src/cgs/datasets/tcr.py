"""TCR (Topic-Conversation Relevance) dataset loader.

Loads meeting transcripts from the Microsoft TCR dataset (NeurIPS 2024).
Supports ICSI, MeetingBank_rnd30 and SIM_syn100.

Each meeting's topics are treated as ground-truth segments.
Each nonempty transcript line becomes a separate sentence.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from cgs.models import Document

logger = logging.getLogger("cgs.datasets")


# Map user-facing names to (json_filename, top-level key)
SUBCORPUS_MAP = {
    "icsi": ("ICSI.json", "ICSI"),
    "meetingbank": ("MeetingBank_rnd30.json", "MeetingBank_rnd30"),
    "sim": ("SIM_syn100.json", "SIM_syn100"),
}


def _parse_meeting(meeting_id: str, meeting_data: dict) -> Document | None:
    """Parse a single TCR meeting into a Document.

    Each topic in the meeting becomes a ground-truth segment.
    Transcript lines within each topic become sentences.

    Args:
        meeting_id: Unique meeting identifier.
        meeting_data: Dict with 'topics' and 'metadata' keys.

    Returns:
        Document or None if the meeting has insufficient data.
    """
    topics_dict = meeting_data.get("topics", {})
    metadata_raw = meeting_data.get("metadata", {})

    if not topics_dict:
        logger.warning(f"Meeting {meeting_id} has no topics, skipping")
        return None

    sentences: list[str] = []
    speakers: list[str | None] = []
    gt_boundaries: list[int] = []
    gt_titles: list[str] = []

    for topic_name, topic_data in topics_dict.items():
        transcripts = topic_data.get("transcripts", [])
        if not transcripts:
            continue

        # Mark boundary at current sentence index
        boundary_idx = len(sentences)
        gt_boundaries.append(boundary_idx)
        gt_titles.append(topic_name)

        # Each transcript line becomes a sentence.
        # Consecutive lines from same speaker are kept separate (each is a turn).
        for line in transcripts:
            content = line.get("contents", "").strip()
            if not content:
                continue
            speaker = line.get("speaker", "")
            speakers.append(speaker or None)
            if speaker:
                sentences.append(f"{speaker}: {content}")
            else:
                sentences.append(content)

    if len(sentences) < 5 or len(gt_boundaries) < 2:
        logger.warning(
            f"Meeting {meeting_id} too short ({len(sentences)} sentences, "
            f"{len(gt_boundaries)} segments), skipping"
        )
        return None

    # Estimate duration from metadata timestamps
    start_s = metadata_raw.get("meeting_start_s", 0)
    end_s = metadata_raw.get("meeting_end_s", 0)
    duration = end_s - start_s if end_s > start_s else None

    doc_metadata = {
        "source": "tcr",
        "topic_annotation_source": metadata_raw.get("topic_annotation_source", ""),
        "timestamp_source": metadata_raw.get("timestamp_source", ""),
        "n_speakers": len(set(
            line.get("speaker", "")
            for td in topics_dict.values()
            for line in td.get("transcripts", [])
        )),
    }

    return Document(
        id=meeting_id,
        sentences=sentences,
        speakers=speakers,
        gt_boundaries=gt_boundaries,
        gt_titles=gt_titles,
        duration_seconds=duration if duration and duration > 0 else None,
        metadata=doc_metadata,
    )


def load_tcr(subcorpus: str = "icsi", *, data_root: str | Path = "data") -> list[Document]:
    """Load a TCR sub-corpus as a list of Documents.

    Args:
        subcorpus: One of 'icsi', 'meetingbank' or 'sim'.

    Returns:
        List of Document objects.
    """
    TCR_DIR = Path(data_root) / "raw/tcr/data"
    key = subcorpus.lower()
    if key not in SUBCORPUS_MAP:
        raise ValueError(
            f"Unknown TCR sub-corpus: {subcorpus}. "
            f"Choose from {list(SUBCORPUS_MAP.keys())}"
        )

    json_filename, top_key = SUBCORPUS_MAP[key]
    json_path = TCR_DIR / json_filename

    if not json_path.exists():
        raise FileNotFoundError(
            f"TCR data not found at {json_path}. "
            "Run: git clone https://github.com/microsoft/topic_conversation.git data/raw/tcr"
        )

    logger.info(f"Loading TCR {subcorpus} from {json_path}...")
    with open(json_path) as f:
        raw = json.load(f)

    meetings_dict = raw.get(top_key, {})

    documents = []
    for meeting_id, meeting_data in meetings_dict.items():
        doc = _parse_meeting(meeting_id, meeting_data)
        if doc is not None:
            documents.append(doc)

    logger.info(f"Loaded {len(documents)} TCR/{subcorpus} documents")
    return documents
