"""Real Qt controls and napari's on-disk plugin preferences working together."""

import numpy as np
import pytest
import tifffile
from napari.settings import get_plugin_settings
from simulator import gaussian_image

from napari_localize_psf.config import LocalizationConfig
from napari_localize_psf.widget import LocalizationWidget

pytestmark = pytest.mark.integration


def add_source(viewer, path, *, spacing=None):
    image, _, original_spacing, origin = gaussian_image()
    spacing = original_spacing if spacing is None else spacing
    data = np.broadcast_to(image, (5, *image.shape)).copy()
    tifffile.imwrite(
        path,
        data,
        ome=True,
        photometric="minisblack",
        metadata={
            "axes": "TZYX",
            **{f"PhysicalSize{axis}": size for axis, size in zip("ZYX", spacing, strict=True)},
            **{f"PhysicalSize{axis}Unit": "µm" for axis in "ZYX"},
            "TimeIncrement": 0.03,
            "TimeIncrementUnit": "s",
        },
    )
    return viewer.add_image(
        data,
        name=path.stem,
        axis_labels=("t", "z", "y", "x"),
        scale=(0.03, *spacing),
        translate=(0, *origin),
        units=("s", "um", "um", "um"),
        metadata={"napari_localize_psf": {"input_uri": str(path), "source_channel": 0}},
    )


def preference_file(path):
    # A fresh instance of the actual generated production settings model reads
    # the real YAML file; no settings API or storage implementation is replaced.
    return type(get_plugin_settings("napari-localize-psf"))(config_path=path)


def test_gui_parameters_restore_from_napari_preferences(viewer, qtbot, tmp_path):
    add_source(viewer, tmp_path / "counts.ome.tif")
    path = tmp_path / "preferences" / "napari-localize-psf.yaml"
    preferences = preference_file(path)
    widget = LocalizationWidget(viewer, preferences=preferences)
    qtbot.addWidget(widget)
    widget.model.setCurrentText("Asymmetric 2D Gaussian")
    widget.threshold.setValue(0.25)
    widget.weights.setCurrentText(str(tmp_path / "custom.onnx"))
    widget.median_filter.setChecked(False)
    widget.exclude_edges.setChecked(False)
    widget.edge_margin.setValue(5)
    widget.collapse_priors.setChecked(False)
    widget.inference_batch.setValue(24)
    widget.manual.setChecked(True)
    widget.indices["timepoint"].setValue(3)
    widget.indices["z_plane"].setValue(4)
    widget.geometry.item(1, 0).setText("2")
    widget.geometry.item(1, 1).setText("35")
    widget.geometry.item(1, 2).setText("0.17")
    widget.fit_roi["y"].setValue(2.3)
    widget.show_fit_windows.setChecked(False)
    widget.parameters.item(0, 0).setText("12")
    widget.parameters.item(0, 1).setText("500")
    widget.parameters.item(0, 2).setText("25")
    widget.parameters.cellWidget(0, 3).setChecked(True)
    widget.optics["numerical_aperture"].setValue(1.2)
    widget.solver["roi_batch_size"].setValue(48)
    widget.estimator.setCurrentText("LSE")
    widget.covariance.setChecked(True)
    widget.amplitude_min.setText("30")
    widget.fit_convergence.setCurrentText("Pass")
    widget.batch_all.setChecked(False)
    widget.output.setText(str(tmp_path / "output"))
    widget.results_path.setText(str(tmp_path / "other-results.parquet"))
    widget.results_all_timepoints.setChecked(False)
    widget.results_timepoint.setValue(2)
    widget.tracking_frames["first"].setValue(1)
    widget.tracking_frames["last"].setValue(4)
    widget.tracking_frame_interval.setValue(0.125)
    widget.tracking_ranges["y"].setValue(0.45)
    widget.tracking_memory.setValue(7)
    widget.tracking_min_length.setValue(3)
    widget.tracking_adaptive_stop.setValue(0.05)
    widget.tracking_adaptive_step.setValue(0.8)
    widget.tracking_drift_correction.setChecked(True)
    widget.tracking_package.setCurrentText("LapTrack")
    widget.tracking_max_distance.setValue(0.32)
    widget.tracking_gap_frames.setValue(3)
    widget.tracking_workers.setValue(2)
    widget.tracking_converged.setChecked(False)
    widget.tracking_all_channels.setChecked(True)
    widget.psf_roi["x"].setValue(31)
    widget.display.limit_tracks.setChecked(True)
    widget.display.track_window.setValue(2)
    widget.tracking_tabs.setCurrentIndex(1)
    widget.tabs.setCurrentIndex(6)
    widget._config_path = tmp_path / "localization.json"
    expected = widget.current_config()
    widget.close()
    assert path.is_file()
    # Display shutdown resets controls, but the saved preferences retain them.
    assert preferences.display.limit_tracks
    loaded = preference_file(path)
    restored = LocalizationWidget(viewer, preferences=loaded)
    qtbot.addWidget(restored)
    assert restored.current_config() == expected
    assert not restored.show_fit_windows.isChecked()
    assert restored.manual.isChecked()
    assert restored.weights.currentText() == str(tmp_path / "custom.onnx")
    assert restored.parameters.cellWidget(0, 3).isChecked()
    assert restored.output.text() == str(tmp_path / "output")
    assert restored.results_path.text() == str(tmp_path / "other-results.parquet")
    assert restored.tracking_path.text() == restored.results_path.text()
    assert not restored.results_all_timepoints.isChecked()
    assert restored.results_timepoint.value() == 2
    assert restored.tracking_frames["first"].value() == 1
    assert restored.tracking_frames["last"].value() == 4
    assert restored.tracking_frame_interval.value() == 0.125
    assert restored.tracking_ranges["y"].value() == 0.45
    assert restored.tracking_memory.value() == 7
    assert restored.tracking_min_length.value() == 3
    assert restored.tracking_adaptive_stop.value() == 0.05
    assert restored.tracking_adaptive_step.value() == 0.8
    assert restored.tracking_adaptive_step.isEnabled()
    assert restored.tracking_drift_correction.isChecked()
    assert restored.tracking_package.currentText() == "LapTrack"
    assert restored.tracking_max_distance.value() == 0.32
    assert restored.tracking_gap_frames.value() == 3
    assert restored.tracking_workers.value() == 2
    assert not restored.tracking_workers.isHidden()
    assert restored.tracking_adaptive_stop.isHidden()
    assert not restored.tracking_converged.isChecked()
    assert restored.tracking_all_channels.isChecked()
    assert restored.psf_roi["x"].value() == 31
    assert restored.display.limit_tracks.isChecked()
    assert restored.display.track_window.value() == 2
    assert restored.tabs.currentIndex() == 6
    assert restored.tracking_tabs.currentIndex() == 1
    assert restored._config_path == tmp_path / "localization.json"
    assert restored._worker is None and restored.detector._detector is None


def test_preferences_dialog_values_and_controls_share_native_settings(viewer, qtbot, tmp_path):
    path = tmp_path / "napari-localize-psf.yaml"
    preferences = preference_file(path)
    widget = LocalizationWidget(viewer, preferences=preferences)
    qtbot.addWidget(widget)
    preferences.detection.threshold = 0.42
    assert widget.threshold.value() == 0.42
    widget.tracking_memory.setValue(9)
    assert preferences.tracking.tracking_memory == 9
    loaded = preference_file(path)
    assert loaded.detection.threshold == 0.42
    assert loaded.tracking.tracking_memory == 9
    preferences.session.remember = False
    widget.threshold.setValue(0.72)
    widget.close()
    loaded = preference_file(path)
    assert loaded.detection.threshold == 0.42
    disabled = LocalizationWidget(viewer, preferences=loaded)
    qtbot.addWidget(disabled)
    assert disabled.threshold.value() == LocalizationConfig().intensity_threshold


def test_new_image_uses_its_own_geometry_and_frame_calibration(viewer, qtbot, tmp_path):
    first = add_source(viewer, tmp_path / "first.ome.tif")
    path = tmp_path / "napari-localize-psf.yaml"
    widget = LocalizationWidget(viewer, preferences=preference_file(path))
    qtbot.addWidget(widget)
    widget.threshold.setValue(0.25)
    widget.manual.setChecked(True)
    widget.geometry.item(1, 0).setText("2")
    widget.geometry.item(1, 2).setText("0.7")
    widget.indices["timepoint"].setValue(3)
    widget.tracking_frame_interval.setValue(0.5)
    widget.close()
    viewer.layers.remove(first)
    spacing = (0.5, 0.2, 0.3)
    add_source(viewer, tmp_path / "second.ome.tif", spacing=spacing)
    restored = LocalizationWidget(viewer, preferences=preference_file(path))
    qtbot.addWidget(restored)
    assert restored.threshold.value() == 0.25
    assert not restored.manual.isChecked()
    assert restored.geometry.item(1, 0).text() == "0"
    assert restored.indices["timepoint"].value() == 0
    assert restored.tracking_frame_interval.value() == 0.03
    np.testing.assert_allclose(restored.current_config().voxel_size_zyx_um, spacing)


def test_source_settings_wait_for_matching_image_and_roi(viewer, qtbot, tmp_path):
    image_path = tmp_path / "counts.ome.tif"
    source = add_source(viewer, image_path)
    path = tmp_path / "napari-localize-psf.yaml"
    widget = LocalizationWidget(viewer, preferences=preference_file(path))
    qtbot.addWidget(widget)
    widget.geometry.item(1, 0).setText("3")
    roi = viewer.add_shapes(
        [np.array([[1, 1], [1, 5], [5, 5], [5, 1]])],
        shape_type="rectangle",
        name="Cell ROI",
    )
    widget.display.roi_layers.setCurrentIndex(widget.display.roi_layers.findText(roi.name))
    widget.close()
    viewer.layers.remove(roi)
    viewer.layers.remove(source)
    restored = LocalizationWidget(viewer, preferences=preference_file(path))
    qtbot.addWidget(restored)
    assert restored.path.text() == str(image_path)
    assert not viewer.layers and restored._worker is None
    moved = tmp_path / "moved" / image_path.name
    moved.parent.mkdir()
    image_path.rename(moved)
    restored.path.setText(str(moved))
    restored._open()
    assert restored.layers.count() == 1, restored.status.text()
    assert restored.path.text() == str(moved)
    assert restored.geometry.item(1, 0).text() == "3"
    next_roi = viewer.add_shapes(
        [np.array([[1, 1], [1, 5], [5, 5], [5, 1]])],
        shape_type="rectangle",
        name="Cell ROI",
    )
    assert restored.display.roi_layers.currentData() == next_roi


def test_preference_events_disconnect_when_dock_closes(viewer, qtbot, tmp_path):
    preferences = preference_file(tmp_path / "napari-localize-psf.yaml")
    widget = LocalizationWidget(viewer, preferences=preferences)
    qtbot.addWidget(widget)
    widget.close()
    previous = widget.threshold.value()
    preferences.detection.threshold = 0.7
    assert widget.threshold.value() == previous
