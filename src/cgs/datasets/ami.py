"""AMI Meeting Corpus loader (topic segmentation).

Reads topic-segmented meeting JSONs produced by the guokan-shang/ami-and-icsi-corpora
converter from the Edinburgh AMI manual annotations v1.6.2. The loader:
  - Reads converted meeting topic JSON files.
  - Sorts meeting IDs alphabetically; the first five form the development split.
  - Excludes opening and closing topics by default.
  - Uses top-level topics for linear segmentation.

Each nonempty dialogue act becomes a sentence, with its speaker prefix. Boundaries mark
the dialogue-act index that starts each top-level topic.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from cgs.models import Document

logger = logging.getLogger("cgs.datasets")


# Opening and closing topics excluded by the default loader.
FUNCTIONAL_TOPIC_TYPES = frozenset({"opening", "closing"})

# Number of alphabetically first meetings reserved for development.
N_DEV_MEETINGS = 5


def _strip_functional(topics: list[dict]) -> list[dict]:
    """Drop opening/closing top-level topics."""
    return [t for t in topics if str(t.get("topic", "")).lower() not in FUNCTIONAL_TOPIC_TYPES]


def _parse_meeting(meeting_id: str, topics: list[dict]) -> Document | None:
    """Parse one meeting's top-level topics into a Document.

    Each top-level topic contributes its dialogue acts as consecutive sentences
    and a boundary at the index where that topic begins.
    """
    sentences: list[str] = []
    gt_boundaries: list[int] = []
    gt_titles: list[str] = []
    sub_levels: list[list[int]] = []  # Local subtopic positions; not returned in Document.

    speakers: list[str | None] = []
    starts_s: list[float] = []
    ends_s: list[float] = []

    for topic in topics:
        das = topic.get("dialogueacts", [])
        if not das:
            continue

        boundary_idx = len(sentences)
        gt_boundaries.append(boundary_idx)
        title = topic.get("description")
        if title in (None, "None", ""):
            title = topic.get("topic", "")
        gt_titles.append(str(title))

        # Collect subtopic positions locally; the returned document uses top-level topics.
        subs = topic.get("subtopics")
        if isinstance(subs, list):
            for sub in subs:
                sub_das = sub.get("dialogueacts", [])
                if sub_das:
                    # subtopic L2 boundary inside the current L1 segment
                    sub_levels.append([boundary_idx + len(sentences) - boundary_idx])

        for da in das:
            speaker = da.get("speaker", "")
            text = da.get("text", "").strip()
            if not text:
                continue
            sentences.append(f"{speaker}: {text}" if speaker else text)
            speakers.append(speaker or None)

            try:
                starts_s.append(float(da.get("starttime", "0")))
                ends_s.append(float(da.get("endtime", "0")))
            except ValueError:
                pass

    if len(sentences) < 5 or len(gt_boundaries) < 2:
        logger.warning(
            f"AMI meeting {meeting_id} too short after stripping functional segments "
            f"({len(sentences)} DAs, {len(gt_boundaries)} segments); skipping."
        )
        return None

    duration = None
    if starts_s and ends_s:
        duration = max(ends_s) - min(starts_s)
        if duration <= 0:
            duration = None

    return Document(
        id=meeting_id,
        sentences=sentences,
        speakers=speakers,
        gt_boundaries=gt_boundaries,
        gt_titles=gt_titles,
        duration_seconds=duration,
        metadata={
            "source": "ami",
            "n_speakers": len({s.split(":", 1)[0] for s in sentences if ":" in s}),
            "n_top_level_topics": len(gt_boundaries),
        },
    )


def load_ami(split: str = "test", strip_functional: bool = True, *, data_root: str | Path = "data") -> list[Document]:
    """Load AMI topic-segmentation Documents.

    Args:
        split: 'dev' (alphabetically-first 5 meetings) or 'test' (the rest).
            'train', 'val' and 'validation' are aliases for 'dev'.
        strip_functional: If True (default), drop opening/closing top-level topics
            Set False to retain all top-level topics.

    Returns:
        List of Document objects, one per meeting.
    """
    AMI_DIR = Path(data_root) / "raw/ami"

    if not AMI_DIR.exists() or not any(AMI_DIR.glob("*.json")):
        raise FileNotFoundError(
            f"AMI topic JSONs not found at {AMI_DIR}. "
            "Convert from ami_public_manual_1.6.2.zip via "
            "data/raw/ami_guokan/ami-corpus/{dialogueActs.py, topics.py}."
        )

    meeting_files = sorted(AMI_DIR.glob("*.json"))
    meeting_ids = [p.stem for p in meeting_files]

    split = split.lower()
    if split in ("train", "dev", "val", "validation"):
        selected = meeting_ids[:N_DEV_MEETINGS]
        split_name = "dev"
    elif split == "test":
        selected = meeting_ids[N_DEV_MEETINGS:]
        split_name = "test"
    else:
        raise ValueError(f"Unknown AMI split '{split}'. Use 'dev' or 'test'.")

    logger.info(
        f"Loading AMI {split_name} from {AMI_DIR} ({len(selected)}/{len(meeting_ids)} meetings; "
        f"strip_functional={strip_functional})..."
    )

    documents: list[Document] = []
    for mid in selected:
        raw = json.loads((AMI_DIR / f"{mid}.json").read_text())
        topics = _strip_functional(raw) if strip_functional else raw
        doc = _parse_meeting(mid, topics)
        if doc is not None:
            documents.append(doc)

    logger.info(f"Loaded {len(documents)} AMI {split_name} meetings.")
    return documents
