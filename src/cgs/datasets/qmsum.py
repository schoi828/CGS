"""QMSum Parliament loader.

QMSum (Zhong et al. 2021, NAACL) provides topic-annotated meeting transcripts.
We use the PARLIAMENT subset (committee/parliamentary meetings) only, to avoid
overlap with the AMI and ICSI subsets that we already evaluate on separately.

Each parliamentary meeting carries explicit topic-range annotations: every
topic has `topic_start_line` and `topic_end_line` over an utterance-level
sequence ("line_id"). Utterances are spoken turns by a single speaker. We
treat each utterance as one "sentence" for the segmentation task; topic
transitions are the ground-truth boundaries.

The PARLIAMENT subset has 20 meetings (covid_*, education_*), with 3-9
topics per meeting and 91-370 utterances per meeting. The data file ships
inside the TCR (Gu et al. 2024) bundle at
data/raw/tcr/data/QMSum_Parliament.json.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from cgs.models import Document

logger = logging.getLogger("cgs.datasets")



def load_qmsum_parliament(split: str = "test", *, data_root: str | Path = "data") -> list[Document]:
    """Load the QMSum Parliament subset as a list of Documents.

    Args:
        split: Ignored — QMSum Parliament is small (20 meetings) and used
            as a single test set. Accepted for loader signature compatibility.

    Returns:
        List of Document objects, one per parliamentary meeting.
    """
    QMSUM_PARLIAMENT_PATH = Path(data_root) / "raw/tcr/data/QMSum_Parliament.json"
    if not QMSUM_PARLIAMENT_PATH.exists():
        raise FileNotFoundError(
            f"QMSum Parliament data not found at {QMSUM_PARLIAMENT_PATH}. "
            f"It ships as part of the TCR (Gu et al. 2024) data bundle."
        )

    raw = json.loads(QMSUM_PARLIAMENT_PATH.read_text())
    meetings = raw["QMSum_Parliament"]

    docs: list[Document] = []
    for mid, meeting in meetings.items():
        topics = meeting.get("topics", {})

        # Skip the trailing "Ending_no_topic" placeholder — it just marks the
        # tail of the transcript with no semantic topic.
        named_topics = [(name, t) for name, t in topics.items()
                        if name != "Ending_no_topic"]
        if len(named_topics) < 2:
            logger.info(
                f"QMSum_Parliament meeting {mid} too short "
                f"({len(named_topics)} topics), skipping"
            )
            continue

        # Sort topics by their start line. They should already be in order
        # but we sort defensively.
        named_topics.sort(key=lambda kv: kv[1].get("topic_start_line", 0))

        sentences: list[str] = []
        speakers: list[str | None] = []
        gt_boundaries: list[int] = []

        # Each topic's transcripts -> append to the sentence stream; record
        # the FIRST index of each topic's transcripts as a boundary.
        for name, t in named_topics:
            trans = t.get("transcripts", []) or []
            if not trans:
                continue
            # The position where this topic STARTS in the global sentence
            # stream is the current length of `sentences`.
            gt_boundaries.append(len(sentences))
            for utt in trans:
                speaker = utt.get("speaker", "?")
                content = (utt.get("contents", "") or "").strip()
                if not content:
                    continue
                sentences.append(f"{speaker}: {content}")
                speakers.append(utt.get("speaker") or None)

        # Tail: if there is an Ending_no_topic with substantive content,
        # include it as a tail (but it does NOT introduce a new GT boundary).
        ending = topics.get("Ending_no_topic")
        if ending and isinstance(ending, dict):
            for utt in ending.get("transcripts", []) or []:
                content = (utt.get("contents", "") or "").strip()
                if not content:
                    continue
                speaker = utt.get("speaker", "?")
                sentences.append(f"{speaker}: {content}")
                speakers.append(utt.get("speaker") or None)

        if len(sentences) < 5 or len(gt_boundaries) < 2:
            logger.info(
                f"QMSum_Parliament meeting {mid} too short after extraction "
                f"({len(sentences)} sentences, {len(gt_boundaries)} segments); "
                f"skipping"
            )
            continue

        # Duration: meeting_end_s - meeting_start_s (if available)
        md = meeting.get("metadata", {}) or {}
        meeting_start_s = float(md.get("meeting_start_s", 0.0) or 0.0)
        meeting_end_s = float(md.get("meeting_end_s", 0.0) or 0.0)
        duration_s = max(0.0, meeting_end_s - meeting_start_s)

        doc = Document(
            id=f"QMSum_Parl_{mid}",
            sentences=sentences,
            speakers=speakers,
            gt_boundaries=gt_boundaries,
            duration_seconds=duration_s if duration_s > 0 else None,
        )
        docs.append(doc)

    logger.info(
        f"Loaded {len(docs)} QMSum Parliament documents; "
        f"median segments {sorted(len(d.gt_boundaries) for d in docs)[len(docs)//2]}"
    )
    return docs
