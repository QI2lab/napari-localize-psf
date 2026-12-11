"""Display-only adapters for napari localization points and trajectory layers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.path import Path
from matplotlib.transforms import Affine2D
from napari.layers import Image, Layer, Points, Shapes, Tracks
from napari.utils.transforms import Affine
from qtpy.QtCore import QSignalBlocker
from qtpy.QtWidgets import QCheckBox, QComboBox, QFormLayout, QLabel, QPushButton, QSpinBox, QWidget

if TYPE_CHECKING:
    from napari import Viewer

_TRANSFORM_EVENTS = ("scale", "translate", "rotate", "shear", "affine", "axis_labels")


def _world_transform(layer: Layer) -> Affine:
    """Compose napari's public transforms from layer pixels to world coordinates."""
    return layer.affine.compose(
        Affine(
            scale=layer.scale,
            translate=layer.translate,
            rotate=layer.rotate,
            shear=layer.shear,
            ndim=layer.ndim,
        )
    )


def roi_selection(
    roi: Shapes, layer: Layer, positions: np.ndarray, *, connect: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Test pixel centers against the union of closed, planar napari shapes.

    Positions use the overlay's axis order and pixel coordinates. Full layer
    transforms align them with ROI data, with napari's trailing-axis alignment
    for lower-dimensional Shapes layers. A shape's two varying spatial axes
    define its plane; it extends through all times, channels and the remaining
    spatial axis. Matplotlib handles subpixel polygon/ellipse containment.
    Open paths and lines do not define an area and are ignored.
    Return the inclusion mask and, when requested, a mask of edges to the
    preceding row that lie entirely inside a closed shape. This also prevents
    connections across concave boundaries or between disjoint shapes.
    """
    inside = np.zeros(len(positions), dtype=bool)
    connected = np.zeros(len(positions), dtype=bool)
    labels = ([""] * roi.ndim + list(layer.axis_labels))[-roi.ndim :]
    world = _world_transform(layer)(positions)
    aligned = np.zeros((len(positions), roi.ndim))
    count = min(roi.ndim, layer.ndim)
    aligned[:, -count:] = world[:, -count:]
    points = _world_transform(roi).inverse(aligned)
    for vertices, kind in zip(roi.data, roi.shape_type, strict=True):
        if kind not in {"rectangle", "polygon", "ellipse"}:
            continue
        plane = np.flatnonzero(np.ptp(vertices, axis=0) > 1e-10)
        if len(plane) != 2 or any(str(labels[i]).lower() not in ("z", "y", "x") for i in plane):
            raise ValueError("Draw the ROI in a spatial plane (XY, XZ or YZ).")
        boundary = vertices[:, plane]
        if kind == "ellipse":
            matrix = np.eye(3)
            matrix[:2, 0] = (boundary[1] - boundary[0]) / 2
            matrix[:2, 1] = (boundary[3] - boundary[0]) / 2
            matrix[:2, 2] = (boundary[0] + boundary[2]) / 2
            path = Path.unit_circle().transformed(Affine2D(matrix))
        else:
            path = Path(np.vstack((boundary, boundary[0])), closed=True)
        # Both orientations include boundary points within a subpixel tolerance.
        projected = points[:, plane]
        current = path.contains_points(projected, radius=1e-9)
        current |= path.contains_points(projected, radius=-1e-9)
        inside |= current
        if connect:
            for index in np.flatnonzero(current[1:] & current[:-1]) + 1:
                if not connected[index]:
                    connected[index] = not path.intersects_path(
                        Path(projected[index - 1 : index + 1]), filled=False
                    )
    return inside, connected


@dataclass
class _TrackOverlay:
    """Retain complete rows while spatial filtering rebuilds displayed fragments."""

    data: np.ndarray
    features: pd.DataFrame
    span: int
    hidden_visibility: bool | None = None


class DisplayControls(QWidget):
    """Filter owned overlays without changing localization/tracking inputs or files."""

    def __init__(self, viewer: Viewer, source: Callable[[], Image | None]) -> None:
        super().__init__()
        self.viewer = viewer
        self._source = source
        self._points: dict[Points, np.ndarray] = {}
        self._tracks: dict[Tracks, _TrackOverlay] = {}
        self._shapes: set[Shapes] = set()
        self._roi: Shapes | None = None
        self._fit_windows: Shapes | None = None
        self._fit_priors: Points | None = None
        self._fit_rectangles = np.empty((0, 4, 2))
        self._closed = False
        form = QFormLayout(self)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.limit_tracks = QCheckBox("Limit tracks around the current timepoint")
        self.track_window = QSpinBox()
        self.track_window.setRange(1, 1_000_000)
        self.track_window.setValue(10)
        self.track_window.setEnabled(False)
        self.limit_tracks.toggled.connect(self.track_window.setEnabled)
        self.limit_tracks.toggled.connect(self._update_track_windows)
        self.track_window.valueChanged.connect(self._update_track_windows)
        form.addRow(self.limit_tracks)
        form.addRow("Track time window (± frames)", self.track_window)
        self.roi_layers = QComboBox()
        self.roi_layers.addItem("No ROI filter", None)
        self.roi_layers.currentIndexChanged.connect(self._select_roi)
        form.addRow("ROI Shapes layer", self.roi_layers)
        self.draw_button = QPushButton("Draw ROI")
        self.draw_button.clicked.connect(self._draw_roi)
        form.addRow(self.draw_button)
        note = QLabel(
            "Draw a rectangle, ellipse or polygon in a spatial plane using napari's "
            "Shapes tools. All closed shapes in the selected layer form the ROI. "
            "The ROI applies to localization points and track detections at every "
            "time, channel and depth outside the drawn plane. Tracks split when "
            "detections leave the ROI or connections cross its boundary. Changes affect display only."
        )
        note.setWordWrap(True)
        form.addRow(note)
        self.status = QLabel()
        self.status.setWordWrap(True)
        form.addRow(self.status)
        self.viewer.layers.events.inserted.connect(self._refresh_layers)
        self.viewer.layers.events.removed.connect(self._refresh_layers)
        self._refresh_layers()

    def add_points(self, layer: Points) -> None:
        """Register a plugin overlay, preserving its acceptance mask independently."""
        self._points[layer] = np.asarray(layer.shown, dtype=bool).copy()
        for name in (*_TRANSFORM_EVENTS, "data"):
            getattr(layer.events, name).connect(self._apply_roi)
        self._apply_roi()

    def set_point_mask(self, layer: Points, mask: np.ndarray) -> None:
        """Combine upstream fit acceptance with the current display ROI."""
        self._points[layer] = np.asarray(mask, dtype=bool).copy()
        self._apply_roi()

    def set_fit_windows(self, priors: Points | None, rectangles: np.ndarray | None = None) -> None:
        """Show XY outlines in source pixels, following the associated centroid mask.

        ``rectangles`` has shape (N, 4, D), with one rectangle per prior in the
        same pixel axes. Native Shapes retains the priors' complete transforms,
        units and T/C/Z slicing. Passing None removes the owned display overlay.
        """
        if priors is None:
            windows, self._fit_windows = self._fit_windows, None
            self._fit_priors = None
            self._fit_rectangles = np.empty((0, 4, 2))
            if windows is not None and windows in self.viewer.layers:
                self.viewer.layers.remove(windows)
            return
        assert rectangles is not None
        self._fit_priors, self._fit_rectangles = priors, rectangles
        if self._fit_windows is None or self._fit_windows not in self.viewer.layers:
            active = self.viewer.layers.selection.active
            self._fit_windows = self.viewer.add_shapes(
                rectangles[priors.shown],
                ndim=priors.ndim,
                shape_type="rectangle",
                name="U-FISH fit windows",
                **{name: getattr(priors, name) for name in (*_TRANSFORM_EVENTS, "units")},
                face_color="transparent",
                edge_color="cyan",
                edge_width=1,
                metadata={"localization_output": True},
            )
            self.viewer.layers.selection.active = active
        self._update_fit_windows()

    def _update_fit_windows(self) -> None:
        """Keep only windows whose centroid passes the current display ROI."""
        if self._fit_windows is not None and self._fit_priors is not None:
            self._fit_windows.data = self._fit_rectangles[self._fit_priors.shown]
            self._fit_windows.editable = False
            self._fit_windows.visible = self._fit_priors.visible

    def add_tracks(self, layer: Tracks) -> None:
        """Capture tracks sorted by particle/time; time coordinates are frame indices."""
        data = layer.data.copy()
        span = max(1, int(np.ptp(data[:, 1])) + 1)
        self._tracks[layer] = _TrackOverlay(data, layer.features.copy(), span)
        for name in _TRANSFORM_EVENTS:
            getattr(layer.events, name).connect(self._apply_roi)
        self._update_track_windows()
        self._apply_roi()

    def _update_track_windows(self, *args: object) -> None:
        """Let napari follow its time slider without rebuilding trajectories per frame."""
        for layer, saved in self._tracks.items():
            length = self.track_window.value() if self.limit_tracks.isChecked() else saved.span
            layer.tail_length = length
            layer.head_length = length

    def _refresh_layers(self, *args: object) -> None:
        """Keep ROI selection stable and release removed overlay/event references."""
        if self._closed:
            return
        if self._fit_priors is not None and self._fit_priors not in self.viewer.layers:
            self.set_fit_windows(None)
        for registry in (self._points, self._tracks):
            for layer in list(registry):
                if layer not in self.viewer.layers:
                    for name in _TRANSFORM_EVENTS:
                        getattr(layer.events, name).disconnect(self._apply_roi)
                    if isinstance(layer, Points):
                        layer.events.data.disconnect(self._apply_roi)
                    del registry[layer]
        shapes = [
            layer
            for layer in self.viewer.layers
            if isinstance(layer, Shapes) and not layer.metadata.get("localization_output")
        ]
        for layer in self._shapes - set(shapes):
            layer.events.name.disconnect(self._refresh_layers)
        for layer in set(shapes) - self._shapes:
            layer.events.name.connect(self._refresh_layers)
        self._shapes = set(shapes)
        selected = self.roi_layers.currentData()
        with QSignalBlocker(self.roi_layers):
            self.roi_layers.clear()
            self.roi_layers.addItem("No ROI filter", None)
            for layer in shapes:
                self.roi_layers.addItem(layer.name, layer)
            self.roi_layers.setCurrentIndex(shapes.index(selected) + 1 if selected in shapes else 0)
        self._select_roi()

    def _select_roi(self, *args: object) -> None:
        """Follow edits and transforms of the selected Shapes layer."""
        selected = self.roi_layers.currentData()
        if selected is self._roi:
            return
        if self._roi is not None:
            for name in (*_TRANSFORM_EVENTS, "data"):
                getattr(self._roi.events, name).disconnect(self._apply_roi)
        self._roi = selected
        if self._roi is not None:
            for name in (*_TRANSFORM_EVENTS, "data"):
                getattr(self._roi.events, name).connect(self._apply_roi)
        self._apply_roi()

    def _draw_roi(self) -> None:
        """Start a native Shapes layer with the source's pixel/world geometry."""
        source = self._source()
        if source is None:
            self.status.setText("Select an image in Data before drawing an ROI.")
            return
        if self.viewer.dims.ndisplay != 2:
            self.status.setText("Switch napari to a 2D view before drawing an ROI.")
            return
        layer = self.viewer.add_shapes(
            ndim=source.ndim,
            name=f"Display ROI: {source.name}",
            **{
                name: getattr(source, name)
                for name in (
                    "scale",
                    "translate",
                    "rotate",
                    "shear",
                    "affine",
                    "axis_labels",
                    "units",
                )
            },
            face_color="transparent",
            edge_color="magenta",
            edge_width=2,
        )
        self.roi_layers.setCurrentIndex(self.roi_layers.findText(layer.name))
        self.viewer.layers.selection.active = layer
        layer.mode = "add_polygon"

    def _apply_roi(self, *args: object) -> None:
        """Update point visibility and split track rows at excluded detections."""
        if self._closed:
            return
        error = ""
        for layer, base in self._points.items():
            if len(base) != len(layer.data):
                self._points[layer] = base = np.ones(len(layer.data), dtype=bool)
            try:
                mask = (
                    np.ones(len(layer.data), dtype=bool)
                    if self._roi is None
                    else roi_selection(self._roi, layer, layer.data)[0]
                )
            except ValueError as exc:
                error = str(exc)
                mask = np.zeros(len(layer.data), dtype=bool)
            layer.shown = mask & base
        self._update_fit_windows()
        for layer, saved in self._tracks.items():
            data, features = saved.data.copy(), saved.features
            if self._roi is not None:
                try:
                    mask, connected = roi_selection(self._roi, layer, data[:, 1:], connect=True)
                except ValueError as exc:
                    error = str(exc)
                    mask = np.zeros(len(data), dtype=bool)
                    connected = np.zeros(len(data), dtype=bool)
                # New display IDs stop napari connecting across excluded rows.
                preceding = np.r_[False, mask[:-1] & (data[1:, 0] == data[:-1, 0])]
                preceding &= connected
                data[:, 0] = np.cumsum(mask & ~preceding) - 1
                data = data[mask]
                features = features.loc[mask].reset_index(drop=True)
            if not len(data):
                # Napari Tracks cannot accept an empty vertex array.
                if saved.hidden_visibility is None:
                    saved.hidden_visibility = layer.visible
                layer.visible = False
                continue
            if not np.array_equal(layer.data, data):
                color_by = layer.color_by
                layer.color_by = "track_id"
                layer.data = data
                layer.features = features
                if color_by in features:
                    layer.color_by = color_by
            if saved.hidden_visibility is not None:
                layer.visible = saved.hidden_visibility
                saved.hidden_visibility = None
        self.status.setText(
            error
            or (
                "ROI applies at every timepoint. Edit its Shapes layer to update."
                if self._roi
                else ""
            )
        )

    def shutdown(self) -> None:
        """Disconnect viewer and layer events and restore complete displayed overlays."""
        if self._closed:
            return
        self.roi_layers.setCurrentIndex(0)
        self._apply_roi()
        self.limit_tracks.setChecked(False)
        self._closed = True
        self.set_fit_windows(None)
        self.viewer.layers.events.inserted.disconnect(self._refresh_layers)
        self.viewer.layers.events.removed.disconnect(self._refresh_layers)
        for layer in self._shapes:
            layer.events.name.disconnect(self._refresh_layers)
        for layer in (*self._points, *self._tracks):
            for name in _TRANSFORM_EVENTS:
                getattr(layer.events, name).disconnect(self._apply_roi)
            if isinstance(layer, Points):
                layer.events.data.disconnect(self._apply_roi)
        self._points.clear()
        self._tracks.clear()
        self._shapes.clear()
