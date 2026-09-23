"""Cue-Grounded Segmentation."""
from .models import Document, SegmentationResult
from .pipeline import segment

__version__ = "0.1.0"
__all__ = ["Document", "SegmentationResult", "segment"]

