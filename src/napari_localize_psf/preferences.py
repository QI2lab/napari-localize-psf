"""Bind the dock's Qt controls to napari-managed plugin preferences."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from napari.settings import PluginSettings, get_plugin_settings
from napari.utils.events import Event
from qtpy.QtCore import QObject
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QLineEdit,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
)

from .config import same_image_uri

if TYPE_CHECKING:
    from napari.layers import Image

    from .widget import LocalizationWidget

type Control = (
    QCheckBox | QComboBox | QDoubleSpinBox | QLineEdit | QSpinBox | QTableWidgetItem | QTabWidget
)

_LOCATION_FIELDS = {"data.path", "batch.output", "results.results_path", "tracking.tracking_path"}

_GROUPS = {
    "data": ("path", "axes", "model", "indices", "geometry", "manual"),
    "detection": (
        "blend",
        "median_filter",
        "threshold",
        "collapse_priors",
        "exclude_edges",
        "edge_margin",
        "weights",
        "inference_batch",
    ),
    "fits": (
        "fit_roi",
        "show_fit_windows",
        "parameters",
        "optics",
        "estimator",
        "solver",
        "covariance",
    ),
    "filters": ("amplitude_min", "amplitude_max", "fit_convergence", "fit_covariance"),
    "batch": ("batch_all", "output"),
    "results": (
        "results_path",
        "results_all_timepoints",
        "results_timepoint",
        "results_all_channels",
        "results_channel",
    ),
    "tracking": (
        "tracking_package",
        "tracking_path",
        "tracking_frames",
        "tracking_frame_interval",
        "tracking_ranges",
        "tracking_memory",
        "tracking_min_length",
        "tracking_adaptive_stop",
        "tracking_adaptive_step",
        "tracking_drift_correction",
        "tracking_max_distance",
        "tracking_gap_frames",
        "tracking_workers",
        "tracking_converged",
        "tracking_all_channels",
        "tracking_channel",
    ),
    "display": ("limit_tracks", "track_window", "roi_layers"),
    "psf": ("psf_roi",),
    "session": ("tabs", "tracking_tabs"),
}


def preference_controls(widget: LocalizationWidget) -> dict[str, Control]:
    """Name editable controls using their manifest category, attribute and table row.

    Geometry rows retain Z/Y/X order, source pixels and µm; parameter rows retain
    the upstream parameter names and units shown in the table. No scientific
    configuration or layer data are serialized here.
    """
    controls = {}
    for group, names in _GROUPS.items():
        owner = widget.display if group == "display" else widget
        for name in names:
            control = getattr(owner, name)
            if isinstance(control, dict):
                controls.update({f"{group}.{name}_{key}": value for key, value in control.items()})
            elif isinstance(control, QTableWidget):
                for row in range(control.rowCount()):
                    label = control.verticalHeaderItem(row).text().lower()
                    for col in range(control.columnCount()):
                        controls[f"{group}.{name}_{label}_{col}"] = control.cellWidget(
                            row, col
                        ) or control.item(row, col)
            else:
                controls[f"{group}.{name}"] = control
    return controls


def control_value(control: Control) -> bool | int | float | str:
    """Read a scalar GUI value supported by napari's configuration contributions."""
    if isinstance(control, QCheckBox):
        return control.isChecked()
    if isinstance(control, QComboBox):
        return control.currentText()
    if isinstance(control, QTabWidget):
        return control.tabText(control.currentIndex())
    if isinstance(control, (QSpinBox, QDoubleSpinBox)):
        return control.value()
    return control.text()


def _set_control(control: Control, value: bool | int | float | str) -> None:
    """Restore a scalar through Qt's public setters and existing bounds/signals."""
    if isinstance(control, QCheckBox):
        control.setChecked(value)
    elif isinstance(control, QComboBox):
        control.setCurrentText(value)
    elif isinstance(control, QTabWidget):
        for index in range(control.count()):
            if control.tabText(index) == value:
                control.setCurrentIndex(index)
                break
    elif isinstance(control, (QSpinBox, QDoubleSpinBox)):
        control.setValue(value)
    else:
        control.setText(value)


class GuiPreferences(QObject):
    """Use napari's manifest settings for storage, validation, defaults and saving."""

    def __init__(self, widget: LocalizationWidget, settings: PluginSettings | None = None) -> None:
        super().__init__(widget)
        self.widget = widget
        self.settings = (
            settings if settings is not None else get_plugin_settings("napari-localize-psf")
        )
        self.controls = preference_controls(widget)
        self._restoring = True
        self._closed = False
        self._pending_roi = False
        if self.settings.session.remember:
            # Restore the model before its parameter cells and dependent controls.
            for key, control in self.controls.items():
                if self._source_field(key) and key not in _LOCATION_FIELDS:
                    continue
                group, field = key.split(".")
                _set_control(control, getattr(getattr(self.settings, group), field))
            self._pending_roi = (
                widget.display.roi_layers.currentText() != self.settings.display.roi_layers
            )
        self._restoring = False
        for key, control in self.controls.items():
            callback = partial(self._store, key)
            if isinstance(control, QTableWidgetItem):
                continue  # The containing table reports its edited cell below.
            if isinstance(control, QCheckBox):
                control.toggled.connect(callback)
            elif isinstance(control, QComboBox):
                control.currentTextChanged.connect(callback)
            elif isinstance(control, QTabWidget):
                control.currentChanged.connect(callback)
            elif isinstance(control, (QSpinBox, QDoubleSpinBox)):
                control.valueChanged.connect(callback)
            else:
                control.textChanged.connect(callback)
        for name in ("geometry", "parameters"):
            getattr(widget, name).itemChanged.connect(self.save)
        widget.display.roi_layers.activated.connect(partial(self._store, "display.roi_layers"))
        widget.viewer.layers.events.inserted.connect(self._restore_roi)
        self.settings.events.changed.connect(self._settings_changed)
        self._app = QApplication.instance()
        self._app.aboutToQuit.connect(self.save)

    @staticmethod
    def _source_field(key: str) -> bool:
        """Keep geometry, image indices, paths and frame calibration tied to the source."""
        return (
            key.startswith("data.")
            and key != "data.model"
            or key.startswith("results.")
            or key
            in {
                "batch.output",
                "tracking.tracking_path",
                "tracking.tracking_channel",
                "tracking.tracking_frame_interval",
                "tracking.tracking_frames_first",
                "tracking.tracking_frames_last",
                "tracking.tracking_all_channels",
            }
        )

    def _store(self, key: str, *args: object) -> None:
        """Let a control change update its typed, automatically saved napari setting."""
        if self._restoring or self._closed or not self.settings.session.remember:
            return
        if key == "display.roi_layers":
            self._pending_roi = False
        group, field = key.split(".")
        setattr(getattr(self.settings, group), field, control_value(self.controls[key]))

    def _settings_changed(self, event: Event) -> None:
        """Apply edits from napari's Preferences dialog without feeding them back."""
        if self._closed or self._restoring or not self.settings.session.remember:
            return
        key = event.key
        if key not in self.controls:
            return
        self._restoring = True
        try:
            _set_control(self.controls[key], event.value)
            if key == "data.axes":
                self.widget._refresh_geometry()
                self.widget._results_available()
            if key == "display.roi_layers":
                self._pending_roi = self.widget.display.roi_layers.currentText() != event.value
        finally:
            self._restoring = False

    def begin_source_change(self) -> None:
        """Capture the previous source before reader defaults change the controls."""
        if self.widget._layer is not None:
            self.save()
        self._restoring = True

    def end_source_change(self) -> None:
        """Restore source-specific controls only when the recorded image/channel matches."""
        widget, stored = self.widget, self.settings.session
        layer = widget._layer
        try:
            if layer is None:
                return
            metadata = layer.metadata.get("napari_localize_psf", {})
            uri = metadata.get("input_uri", layer.source.path or "")
            channel = metadata.get("source_channel", 0)
            position = metadata.get("position_number", -1)
            if (
                self.settings.session.remember
                and uri
                and (channel, position) == (stored.source_channel, stored.source_position)
                and same_image_uri(
                    stored.source_uri,
                    uri,
                    container_uri=metadata.get("container_uri", ""),
                    allow_container=position == -1,
                )
            ):
                moved = uri != stored.source_uri
                _set_control(widget.axes, self.settings.data.axes)
                widget._refresh_geometry()
                widget._results_available()
                for key, control in self.controls.items():
                    if self._source_field(key) and key != "data.axes":
                        group, field = key.split(".")
                        value = getattr(getattr(self.settings, group), field)
                        if (
                            moved
                            and key in _LOCATION_FIELDS
                            and (
                                key == "data.path"
                                or not value
                                or not Path(value).expanduser().exists()
                            )
                        ):
                            continue
                        _set_control(control, value)
                config_path = Path(stored.config_path) if stored.config_path else None
                if not moved or (config_path is not None and config_path.is_file()):
                    widget._config_path = config_path
        finally:
            self._restoring = False
        self.save()

    def preferred_layer(self, images: list[Image]) -> Image | None:
        """Select a remembered image layer only when it is already in the viewer."""
        if not self.settings.session.remember:
            return None
        return next(
            (layer for layer in images if layer.name == self.settings.session.layer_name), None
        )

    def _restore_roi(self, *args: object) -> None:
        """Re-select a remembered ROI when its actual Shapes layer becomes available."""
        if self._pending_roi and self.settings.session.remember and not self._closed:
            self._restoring = True
            try:
                _set_control(self.widget.display.roi_layers, self.settings.display.roi_layers)
                self._pending_roi = (
                    self.widget.display.roi_layers.currentText() != self.settings.display.roi_layers
                )
            finally:
                self._restoring = False

    def save(self, *args: object) -> None:
        """Flush all editable fields before closure; napari owns persistence on disk."""
        if self._restoring or self._closed or not self.settings.session.remember:
            return
        layer = self.widget._layer
        self._restoring = True
        try:
            for key, control in self.controls.items():
                if self._pending_roi and key == "display.roi_layers":
                    continue
                if layer is None and self._source_field(key):
                    continue
                group, field = key.split(".")
                setattr(getattr(self.settings, group), field, control_value(control))
            if layer is not None:
                metadata = layer.metadata.get("napari_localize_psf", {})
                self.settings.session.source_uri = metadata.get(
                    "input_uri", layer.source.path or ""
                )
                self.settings.session.source_channel = metadata.get("source_channel", 0)
                self.settings.session.source_position = metadata.get("position_number", -1)
                self.settings.session.layer_name = layer.name
                self.settings.session.config_path = str(self.widget._config_path or "")
        finally:
            self._restoring = False

    def shutdown(self) -> None:
        """Save before display cleanup changes controls, then disconnect external events."""
        if self._closed:
            return
        self.save()
        self._closed = True
        self.settings.events.changed.disconnect(self._settings_changed)
        self.widget.viewer.layers.events.inserted.disconnect(self._restore_roi)
        self._app.aboutToQuit.disconnect(self.save)
