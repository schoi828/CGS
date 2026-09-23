"""Emergency recovery after Stage-1 generation fails.

If Stage 1 cannot produce a usable record, segment bounded, overlapping
transcript windows and combine their boundary predictions.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
import logging
from typing import Any

from .models import Document, JSONClient, SegmentPrediction, SegmentationResult
from .parsing import deduplicate_predictions

logger = logging.getLogger("cgs.recovery")


@dataclass
class Window:
    sentences: list[str]
    start_idx: int
    end_idx: int
    window_id: int = 0


class WindowManager:
    """The bounded overlapping windows used by emergency recovery."""

    def __init__(
        self, window_duration_sec: float = 1200,
        overlap_duration_sec: float = 120, sec_per_sentence: float = 3.0,
        dedup_tolerance: int = 2, max_windows: int | None = 12,
        max_sentences_per_window: int | None = 400,
    ):
        self.window_duration_sec = window_duration_sec
        self.overlap_duration_sec = overlap_duration_sec
        self.sec_per_sentence = sec_per_sentence
        self.dedup_tolerance = dedup_tolerance
        self.max_windows = max_windows
        self.max_sentences_per_window = max_sentences_per_window

    def _estimate_sps(self, doc: Document) -> float:
        if doc.duration_seconds and doc.n_sentences > 0:
            return doc.duration_seconds / doc.n_sentences
        try:
            words = sum(len(sentence.split()) for sentence in doc.sentences)
            if words > 0 and doc.n_sentences > 0:
                return (words / doc.n_sentences) * (60.0 / 150.0)
        except Exception:
            pass
        return self.sec_per_sentence

    def split_into_windows(
        self, doc: Document, target_n_windows: int | None = None,
    ) -> list[Window]:
        sps = self._estimate_sps(doc)
        n = doc.n_sentences
        window_size = max(10, int(self.window_duration_sec / sps))
        if self.max_sentences_per_window is not None:
            window_size = min(window_size, self.max_sentences_per_window)
        overlap_size = max(2, int(self.overlap_duration_sec / sps))
        overlap_size = min(overlap_size, max(2, window_size // 8))
        effective_max_windows = self.max_windows
        if target_n_windows is not None and target_n_windows >= 1:
            effective_max_windows = target_n_windows
        if effective_max_windows is not None and effective_max_windows > 0 and n > 0:
            step_target = -(-n // effective_max_windows)
            new_window = max(window_size, step_target + overlap_size)
            if new_window > window_size:
                window_size = new_window
                overlap_size = min(overlap_size, max(2, window_size // 8))
        step = max(1, window_size - overlap_size)
        if n <= window_size:
            return [Window(doc.sentences, 0, n, 0)]
        windows = []
        start = 0
        while start < n:
            end = min(start + window_size, n)
            windows.append(Window(doc.sentences[start:end], start, end, len(windows)))
            if end >= n:
                break
            start += step
        return windows

    def deduplicate_predictions(self, predictions):
        return deduplicate_predictions(predictions, self.dedup_tolerance)


def _parse_recovery_predictions(result: Any) -> list[SegmentPrediction]:
    if isinstance(result, list):
        items = result
    elif isinstance(result, dict) and "segments" in result:
        items = result["segments"]
    else:
        items = [result] if isinstance(result, dict) else []
    predictions = []
    for item in items:
        if not isinstance(item, dict):
            continue
        start = item.get("start_sentence")
        if start is None:
            continue
        predictions.append(SegmentPrediction(
            start_sentence=int(start), title=item.get("title", ""),
        ))
    return predictions


def recover(doc: Document, llm: JSONClient, *, temperature: float = 0.3) -> SegmentationResult:
    template = files("cgs.prompts").joinpath("emergency.txt").read_text(encoding="utf-8")
    manager = WindowManager()
    predictions = []
    previous = ""
    for window in manager.split_into_windows(doc):
        numbered = "\n".join(
            f"[{window.start_idx + index}] {sentence}"
            for index, sentence in enumerate(window.sentences)
        )
        context = f"PREVIOUS SEGMENTS (for continuity):\n{previous}\n" if previous else ""
        prompt = template.format(prev_context=context, numbered_sentences=numbered)
        try:
            current = _parse_recovery_predictions(llm.generate(prompt, temperature=temperature))
            predictions.extend(current)
            if current:
                previous = "; ".join(
                    f"[{item.start_sentence}] {item.title}" for item in current[-2:]
                )
        except Exception as exc:
            logger.warning("LLM call failed for window in doc %s: %s", doc.id, exc)
    predictions = manager.deduplicate_predictions(predictions)
    if not predictions:
        predictions = [SegmentPrediction(start_sentence=0, title="Full document")]
    return SegmentationResult(
        doc_id=doc.id, predictions=predictions,
        predicted_boundaries=[item.start_sentence for item in predictions],
        fallback_used=True,
    )
