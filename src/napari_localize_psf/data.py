"""Reader integration and explicit layer-to-physical preview coordinates."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from napari.layers import Image
from numpy.typing import NDArray
from pint import get_application_registry
from pint.errors import PintError

from .config import LocalizationConfig

if TYPE_CHECKING:
    from napari import Viewer
    from napari.types import LayerData, ReaderFunction
    from tensorstore import TensorStore


type Preview = tuple[np.ndarray, tuple[float, float, float], LocalizationConfig]
type ArrayIndex = int | slice | type(Ellipsis)


class _Array(Protocol):
    shape: tuple[int, ...]
    ndim: int
    dtype: np.dtype

    def __getitem__(self, key: tuple[int | slice, ...]) -> NDArray[np.generic]: ...


def source_coordinates(
    points_zyx_px: NDArray[np.floating],
    axes: str,
    *,
    timepoints: int | NDArray[np.integer] = 0,
    channels: int | NDArray[np.integer] = 0,
) -> NDArray[np.float64]:
    """Order full-image ZYX pixels and zero-based T/C indices for a source layer.

    ``axes`` supplies its unique t/c/z/y/x labels. T/C inputs are scalar indices
    or arrays matching the points. Source scale, units and global transforms
    stay on the layer and must be copied to the corresponding points overlay.
    """
    points = np.asarray(points_zyx_px, dtype=float)
    columns = {
        "t": np.broadcast_to(timepoints, (len(points),)),
        "c": np.broadcast_to(channels, (len(points),)),
        **dict(zip("zyx", points.T, strict=True)),
    }
    return np.column_stack([columns[axis] for axis in axes])


def layer_coordinates(
    points_zyx_px: NDArray[np.floating], config: LocalizationConfig
) -> NDArray[np.float64]:
    """Map crop-local ZYX pixels back to the source layer's full axis order."""
    selection = config.preview
    offsets = np.asarray(selection.crop_zyx_px[::2], dtype=float)
    if config.fit_model == "2d" and "z" in selection.axes:
        offsets[0] = selection.z_plane
    points = np.asarray(points_zyx_px, dtype=float) + offsets
    return source_coordinates(
        points, selection.axes, timepoints=selection.timepoint, channels=selection.channel
    )


def fit_window_rectangles(
    points_zyx_px: NDArray[np.floating],
    shape_zyx: tuple[int, ...],
    config: LocalizationConfig,
) -> NDArray[np.float64]:
    """Map upstream XY fit windows to four vertices in source-layer pixel axes.

    Centroids and shape are crop-local ZYX pixels. Upstream rounds centroids,
    converts full widths from µm to odd pixel counts, and clips to the preview.
    Outlines follow pixel edges (start - 0.5, exclusive stop - 0.5), at each
    centroid's Z plane and the preview's T/C indices. Copy the source layer's
    transforms and units when displaying these vertices with napari Shapes.
    """
    from localize_psf.rois import get_centered_rois, get_roi_size

    points = np.asarray(points_zyx_px, dtype=float)
    sizes = get_roi_size(config.fit_roi_size_um[1:], config.voxel_size_zyx_um[1:], ensure_odd=True)
    bounds = get_centered_rois(np.rint(points[:, 1:]).astype(int), sizes, [0, 0], shape_zyx[1:])
    vertices = np.repeat(points[:, None, :], 4, axis=1)
    vertices[:, :, 1] = bounds[:, [0, 0, 1, 1]] - 0.5
    vertices[:, :, 2] = bounds[:, [2, 3, 3, 2]] - 0.5
    return layer_coordinates(vertices.reshape(-1, 3), config).reshape(
        len(points), 4, len(config.preview.axes)
    )


def open_images(viewer: Viewer, path: str | list[str]) -> list[Image]:
    """Open one image layer per position and channel, keeping TCZYX axes per image."""
    if isinstance(path, list) and len(path) > 1:
        return [
            viewer.add_image(data, **attributes)
            for data, attributes, _ in read_ome_tiff(path)
        ]
    return [
        layer
        for layer in viewer.open(path, plugin="napari-localize-psf")
        if isinstance(layer, Image)
    ]


def get_ome_tiff_reader(path: str | list[str]) -> ReaderFunction | None:
    """Connect napari File → Open to the tifffile OME reader."""
    if isinstance(path, list):
        if len(path) != 1:
            return None
        (path,) = path
    if not path.lower().endswith((".tif", ".tiff")):
        return None

    from tifffile import TiffFile

    with TiffFile(path) as tif:
        return read_ome_tiff if tif.is_ome else None


def read_ome_tiff(
    path: str | list[str], *, series: int | None = None, position: int | None = None
) -> list[LayerData]:
    """Adapt tifffile positions, channels and calibration to scalar napari layers."""
    from xml.etree import ElementTree

    import tifffile
    import zarr
    from localize_psf.localization_io import ImagePosition, ome_image_positions

    if isinstance(path, list):
        if len(path) > 1:
            if any(len(ome_image_positions(source)) != 1 for source in path):
                raise ValueError("Select one OME image file for each position")
            layers = read_ome_tiff(path[0])
            for _, attributes, _ in layers:
                attributes["metadata"]["napari_localize_psf"].update(
                    position_number=0, position_files=path
                )
            return layers
        (path,) = path
    positions = (
        [ImagePosition(path, series, position)]
        if series is not None
        else ome_image_positions(path)
    )
    r_positions = None
    with tifffile.TiffFile(path) as stored:
        r_series = [
            (series_index, series)
            for series_index, series in enumerate(stored.series)
            if series.axes.startswith("R")
        ]
        if len(positions) == 1 and len(r_series) == 1:
            series_index, series = r_series[0]
            r_positions = [
                ImagePosition(path, series_index, position) for position in range(series.shape[0])
            ]
            if positions[0].position is None:
                positions = r_positions[:1]
    layers = []
    for index, source in enumerate(positions):
        with tifffile.TiffFile(source.uri) as stored:
            series = stored.series[source.series]
            axes = series.axes.lower()
            r_axis = axes.startswith("r")
            store = zarr.open(series.aszarr(), mode="r")
            arrays = (
                [store[key] for key in store.array_keys()]
                if isinstance(store, zarr.Group)
                else [store]
            )
            levels = [
                next(array for array in arrays if array.shape == level.shape)
                for level in series.levels
            ]
            ome = ElementTree.fromstring(stored.ome_metadata)
            images = [element for element in ome if element.tag.endswith("Image")]
            image_index = (
                source.position
                if r_axis and len(images) == series.shape[0]
                else source.series
            )
            pixels_element = next(
                element for element in images[image_index] if element.tag.endswith("Pixels")
            )
            pixels = pixels_element.attrib
            planes = [
                element.attrib
                for element in pixels_element
                if element.tag.endswith("Plane")
            ]
            if axes.startswith(("p", "r")):
                if source.position is None and levels[0].shape[0] == 1:
                    position = 0
                else:
                    position = source.position
                if position is None or not 0 <= position < levels[0].shape[0]:
                    raise ValueError("Select a valid position in the leading OME-TIFF P dimension")
                levels = [
                    _IndexedArray(level, (position, *(slice(None) for _ in level.shape[1:])))
                    for level in levels
                ]
                if axes.startswith("p") and planes:
                    if isinstance(planes, dict):
                        planes = [planes]
                    order = pixels["DimensionOrder"][2:][::-1]
                    sizes = [int(pixels[f"Size{axis}"]) for axis in order]
                    planes_per_position = int(np.prod(sizes)) // series.shape[0]
                    planes = [
                        plane
                        for plane in planes
                        if np.ravel_multi_index(
                            [int(plane[f"The{axis}"]) for axis in order], sizes
                        )
                        // planes_per_position
                        == position
                    ]
                axes = axes[1:]
            elif source.position is not None:
                raise ValueError("Position selection requires a leading OME-TIFF P dimension")
            if isinstance(planes, dict):
                planes = [planes]
            unit_factors = {
                "meter": 1e6,
                "m": 1e6,
                "centimeter": 1e4,
                "cm": 1e4,
                "millimeter": 1e3,
                "mm": 1e3,
                "micrometer": 1,
                "um": 1,
                "µm": 1,
                "nanometer": 1e-3,
                "nm": 1e-3,
                "picometer": 1e-6,
                "pm": 1e-6,
            }
            spacing = np.array(
                [
                    float(pixels.get(f"PhysicalSize{axis}", 1))
                    * unit_factors[pixels.get(f"PhysicalSize{axis}Unit", "µm")]
                    for axis in "ZYX"
                ]
            )
            origin = np.zeros(3)
            for axis_index, axis in enumerate("ZYX"):
                translations = [
                    float(plane[f"Position{axis}"])
                    * unit_factors[plane.get(f"Position{axis}Unit", "µm")]
                    - (
                        int(plane.get("TheZ", 0)) * spacing[0]
                        if axis == "Z" and "z" in axes
                        else 0
                    )
                    for plane in planes
                    if f"Position{axis}" in plane
                ]
                if translations:
                    if not np.allclose(translations, translations[0]):
                        raise ValueError("Changing OME-TIFF plane translations require resampling")
                    origin[axis_index] = translations[0]
            info = dict(
                axes=axes,
                voxel_size_zyx_um=spacing,
                origin_zyx_um=origin,
                calibrated_axes="".join(
                    axis.lower() for axis in "ZYX" if f"PhysicalSize{axis}" in pixels
                ),
                time_scale=float(pixels["TimeIncrement"])
                if "TimeIncrement" in pixels
                else 1,
                time_unit=pixels.get("TimeIncrementUnit", "s"),
            )
        axes = info["axes"]
        if not set(axes) <= set("tczyx"):
            raise ValueError("OME-TIFF must have scalar time, channel and spatial axes")
        spacing = dict(zip("zyx", info["voxel_size_zyx_um"], strict=True))
        spacing["t"] = info.get("time_scale", 1)
        origin = dict(zip("zyx", info["origin_zyx_um"], strict=True))
        units = dict.fromkeys(info["calibrated_axes"], "µm")
        units["t"] = info.get("time_unit")
        metadata = dict(
            input_uri=path,
            container_uri=path,
            series=source.series,
            position=source.position,
        )
        name = Path(path).name
        if len(positions) > 1 or source.position is not None:
            metadata["position_number"] = index
            name = f"{name} · Position {index}"
            if r_positions is not None:
                metadata.update(
                    position_number=0,
                    position_files=[path] * len(r_positions),
                    position_selectors=[
                        {"series": source.series, "position": position}
                        for position in range(len(r_positions))
                    ],
                )
        layers.extend(
            _position_layers(
                levels,
                axes,
                tuple(spacing.get(a, 1) for a in axes),
                tuple(origin.get(a, 0) for a in axes),
                tuple(units.get(a) for a in axes),
                name,
                metadata,
            )
        )
    return layers


class _TensorStoreArray:
    """Expose NumPy chunk reads so napari can slice a lazy TensorStore pyramid."""

    def __init__(self, store: TensorStore) -> None:
        self.store = store
        self.shape = store.shape
        self.ndim = store.ndim
        self.dtype = store.dtype.numpy_dtype

    def __getitem__(self, key: tuple[slice | int, ...]) -> np.ndarray:
        return np.asarray(self.store[key])


class _IndexedArray:
    """Expose a lazily indexed view over a Zarr or TensorStore array."""

    def __init__(self, array: _Array, selection: tuple[slice | int, ...]) -> None:
        self.array = array
        self.selection = selection
        self.shape = tuple(
            size for size, index in zip(array.shape, selection, strict=True) if not isinstance(index, int)
        )
        self.ndim = len(self.shape)
        self.size = int(np.prod(self.shape))
        self.dtype = array.dtype

    def __getitem__(self, key: ArrayIndex | tuple[ArrayIndex, ...]) -> NDArray[np.generic]:
        keys = key if isinstance(key, tuple) else (key,)
        if (index := next((i for i, item in enumerate(keys) if item is Ellipsis), -1)) >= 0:
            keys = keys[:index] + (slice(None),) * (self.ndim - len(keys) + 1) + keys[index + 1 :]
        keys = keys + (slice(None),) * (self.ndim - len(keys))
        source_keys = []
        view_index = 0
        for selected in self.selection:
            if isinstance(selected, int):
                source_keys.append(selected)
            else:
                source_keys.append(keys[view_index])
                view_index += 1
        return self.array[tuple(source_keys)]


def _position_layers(
    levels: list[Any],
    axes: str,
    scale: tuple[float, ...],
    translation: tuple[float, ...],
    units: tuple[str | None, ...],
    name: str,
    metadata: dict[str, Any],
) -> list[LayerData]:
    """Split a position's channels into scalar napari layers in stored order."""
    c = axes.find("c")
    kept = [i for i in range(len(axes)) if i != c]
    multiscale = len(levels) > 1
    layers = []
    for channel in range(levels[0].shape[c] if c >= 0 else 1):
        selection = tuple(channel if i == c else slice(None) for i in range(len(axes)))
        data = [_IndexedArray(level, selection) for level in levels] if c >= 0 else levels
        layers.append(
            (
                data if multiscale else data[0],
                dict(
                    name=f"{name} · Channel {channel}" if c >= 0 else name,
                    axis_labels=tuple(axes[i] for i in kept),
                    scale=tuple(scale[i] for i in kept),
                    translate=tuple(translation[i] for i in kept),
                    units=tuple(units[i] or "pixel" for i in kept),
                    multiscale=multiscale,
                    rgb=False,
                    metadata={"napari_localize_psf": dict(metadata, source_channel=channel)},
                ),
                "image",
            )
        )
    return layers


def get_ome_zarr_reader(path: str | list[str]) -> ReaderFunction | None:
    """Connect napari File → Open to the yaozarrs/TensorStore reader."""
    if isinstance(path, list):
        if len(path) != 1:
            return None
        path = path[0]
    if not path.rstrip("/").lower().endswith(".zarr") and not (
        Path(path, "zarr.json").is_file() or Path(path, ".zgroup").is_file()
    ):
        return None
    return read_ome_zarr


def read_ome_zarr(path: str | list[str]) -> list[LayerData]:
    """Load an OME-Zarr image or Bio-Formats collection via lazy TensorStore chunks."""
    from localize_psf.localization_io import (
        ome_zarr_image_paths,
        ome_zarr_image_transform,
        open_ome_zarr_group,
    )

    if isinstance(path, list):
        (path,) = path
    paths = ome_zarr_image_paths(path)
    layers = []
    for index, uri in enumerate(paths):
        group, image = open_ome_zarr_group(uri)
        pyramid = image.multiscales[0]
        axes = "".join(axis.name for axis in pyramid.axes)
        units = tuple(axis.unit for axis in pyramid.axes)
        levels = []
        for level in pyramid.datasets:
            store = group[level.path].to_tensorstore()
            levels.append(_TensorStoreArray(store))
        metadata: dict[str, Any] = dict(input_uri=uri, container_uri=path)
        name = pyramid.name or Path(path).name
        if len(paths) > 1:
            metadata["position_number"] = index
            name = f"{name} · Position {index}"
        scale, translation = ome_zarr_image_transform(pyramid)
        layers.extend(_position_layers(levels, axes, scale, translation, units, name, metadata))
    return layers


def layer_frame_interval(layer: Image, axes: str) -> float | None:
    """Return a uniform source-frame interval in seconds, or None if uncalibrated.

    Respect the layer's complete transform and time-axis units. A transform
    mixing spatial coordinates into time cannot supply a uniform frame clock.
    Missing/non-time units and nonpositive intervals retain frame-based lags.
    """
    if len(axes) != layer.ndim or axes.count("t") != 1:
        return None
    index = axes.index("t")
    origin = np.asarray(layer.data_to_world(np.zeros(layer.ndim)))
    time_row = np.asarray(
        [
            np.asarray(layer.data_to_world(vector))[index] - origin[index]
            for vector in np.eye(layer.ndim)
        ]
    )
    if not np.allclose(np.delete(time_row, index), 0):
        return None
    try:
        seconds = float(
            get_application_registry()
            .Quantity(time_row[index], str(layer.units[index]))
            .to("second")
            .magnitude
        )
    except (PintError, ValueError, TypeError):
        return None
    return seconds if np.isfinite(seconds) and seconds > 0 else None


def layer_calibration(
    layer: Image, axes: str, *, physical: bool = True
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Read diagonal physical transforms with Pint; missing units require manual input.

    Rotated/sheared coordinate frames need an explicit resampling policy and are
    rejected instead of discarding those transforms during localization.
    """
    ndim = len(axes)
    if ndim != layer.ndim:
        raise ValueError("Axis labels must match the selected image dimensions")
    zero = np.asarray(layer.data_to_world(np.zeros(ndim)))
    matrix = np.column_stack(
        [np.asarray(layer.data_to_world(vector)) - zero for vector in np.eye(ndim)]
    )
    if not np.allclose(matrix, np.diag(np.diag(matrix))):
        raise ValueError("Rotate/shear transforms require resampling before localization")
    registry = get_application_registry()
    spacing, origin = [], []
    for axis in "zyx":
        if axis not in axes:
            spacing.append(1.0)
            origin.append(0.0)
            continue
        i = axes.index(axis)
        factor = (
            registry.Quantity(1, str(layer.units[i])).to("micrometer").magnitude if physical else 1
        )
        spacing.append(float(matrix[i, i] * factor))
        origin.append(float(zero[i] * factor))
    if not np.all(np.isfinite(spacing)) or np.any(np.asarray(spacing) <= 0):
        raise ValueError("Voxel sizes must be finite and positive")
    return tuple(spacing), tuple(origin)


def prepare_preview(layer: Image, config: LocalizationConfig) -> Preview:
    """Read only the selected highest-resolution crop and convert it to ZYX.

    Return (image, crop origin in ZYX µm, captured configuration).
    Geometry in config is source geometry. Crop offsets are applied exactly once.
    2D means one XY plane, not a maximum-intensity projection.
    """
    settings = config.preview
    layer_calibration(layer, settings.axes, physical=False)
    data = layer.data[0] if layer.multiscale else layer.data
    if layer.rgb or len(settings.axes) != data.ndim:
        raise ValueError("Select a scalar image with an explicit, matching axis order")
    from localize_psf.localization_io import prepare_volume

    image, origin = prepare_volume(data, config)
    return image, origin, config
