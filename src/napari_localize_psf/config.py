"""Compatibility imports for the upstream configuration contract."""

from collections.abc import Mapping
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit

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


def _path_parts(uri: str) -> tuple[str, ...]:
    """Split local, Windows, and remote paths consistently on any host."""
    if "://" in uri:
        location = urlsplit(uri)
        uri = (location.hostname or "") + unquote(location.path)
    return PurePosixPath(uri.replace("\\", "/")).parts


def _image_path(parts: tuple[str, ...], group_depth: int = 0) -> tuple[str, ...]:
    """Keep the dataset name and any group path inside its store."""
    if parts and parts[-1].lower().endswith((".tif", ".tiff")):
        return parts[-1:]
    for index in reversed(range(len(parts))):
        if parts[index].lower().endswith(".zarr"):
            return parts[index:]
    return parts[-(group_depth + 1) :]


def same_image_uri(
    saved_uri: str,
    uri: str,
    *,
    container_uri: str = "",
    allow_container: bool = False,
    allow_moved_source: bool = False,
) -> bool:
    """Compare portable image names, preserving the group within an OME-Zarr store.

    The reader can supply the container for stores without a .zarr suffix. For a
    single-image collection, legacy provenance may identify its root instead of
    the image group. An explicit rename override still checks the group path.
    """
    saved_parts, selected_parts, container_parts = map(_path_parts, (saved_uri, uri, container_uri))
    group_depth = (
        len(selected_parts) - len(container_parts)
        if container_parts and selected_parts[: len(container_parts)] == container_parts
        else 0
    )
    saved = _image_path(saved_parts, group_depth)
    selected = _image_path(selected_parts, group_depth)
    if saved == selected or (
        allow_moved_source and saved and selected and saved[1:] == selected[1:]
    ):
        return True
    if allow_container and group_depth:
        saved_root = _image_path(saved_parts)
        if saved_root == _image_path(container_parts):
            return True
        if allow_moved_source and len(saved_root) == 1 and saved_root[0].lower().endswith(".zarr"):
            return True
    return False


def matches_source(
    metadata: Mapping[str, object],
    uri: str,
    series: int | None,
    position: int | None,
    *,
    container_uri: str = "",
    allow_container: bool = False,
    allow_moved_source: bool = False,
) -> bool:
    """Match an image and its position independently of the original location."""
    if not uri and series is None and position is None:
        return True
    saved_uri = metadata.get("input_uri")
    if uri and isinstance(saved_uri, str) and saved_uri:
        if not same_image_uri(
            saved_uri,
            uri,
            container_uri=container_uri,
            allow_container=allow_container,
            allow_moved_source=allow_moved_source,
        ):
            return False
    return (series is None or metadata.get("series", 0) == series) and (
        metadata.get("position") == position
    )
