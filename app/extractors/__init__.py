"""Streaming multi-format content extraction and text-type detection."""

from .streaming_reader import (
    DocumentProfile,
    TextSegment,
    classify_text_type,
    iter_segments_from_file,
    iter_segments_from_text,
    profile_file,
    profile_text,
)

__all__ = [
    "DocumentProfile",
    "TextSegment",
    "classify_text_type",
    "iter_segments_from_file",
    "iter_segments_from_text",
    "profile_file",
    "profile_text",
]
