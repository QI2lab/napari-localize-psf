"""Compatibility imports for the upstream configuration contract."""

from collections.abc import Mapping
from pathlib import Path

from localize_psf.config import (
    DEFAULT_PSF_ROI_SIZE_PX,
    FitFilters,
    LocalizationConfig,
    Parameter,
    Positive,
    PreviewSettings,
)

__all__ = [
    "DEFAULT_PSF_ROI_SIZE_PX",
    "FitFilters",
    "LocalizationConfig",
    "Parameter",
    "Positive",
    "PreviewSettings",
]


def matches_source(
    metadata: Mapping[str, object],
    uri: str,
    series: int | None,
    position: int | None,
    *,
    allow_moved_source: bool = False,
) -> bool:
    """Match saved source identity, allowing an explicit override of the URI check."""
    if not uri and series is None and position is None:
        return True
    saved_uri = metadata.get("input_uri")
    if not allow_moved_source and uri and isinstance(saved_uri, str) and saved_uri:
        paths = {
            path.rstrip("/") if "://" in path else str(Path(path).resolve())
            for path in (uri, saved_uri)
        }
        if len(paths) != 1:
            return False
    return (series is None or metadata.get("series", 0) == series) and (
        metadata.get("position") == position
    )
