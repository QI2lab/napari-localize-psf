"""Real Qt tracking previews, saved full runs, native overlays, and settings reloads."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
from napari.layers import Tracks
from napari.utils.transforms import Affine

from napari_localize_psf.widget import LocalizationWidget

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "axes, localizations",
    [("tzyx", "3d"), ("tyxz", "3d"), ("tyx", "2d")],
    indirect=["localizations"],
)
def test_widget_tunes_executes_saves_and_reloads_tracks(viewer, qtbot, localizations, axes):
    path, config = localizations
    shape = {"t": 5, "z": 12, "y": 30, "x": 40}
    scales = {
        "t": 0.015,
        **dict(zip("zyx", np.asarray(config.voxel_size_zyx_um) * 1000, strict=True)),
    }
    offsets = {"t": 3, **dict(zip("zyx", np.asarray(config.origin_zyx_um) * 1000, strict=True))}
    source = viewer.add_image(
        np.zeros(tuple(shape[a] for a in axes), dtype=np.uint8),
        name="counts",
        axis_labels=tuple(axes),
        scale=tuple(scales[a] for a in axes),
        translate=tuple(offsets[a] for a in axes),
        units=tuple("s" if a == "t" else "nm" for a in axes),
        affine=Affine(translate=np.arange(len(axes)) + 5),
        metadata={"napari_localize_psf": {"input_uri": config.input_uri, "source_channel": 0}},
    )
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    titles = [widget.tabs.tabText(i) for i in range(widget.tabs.count())]
    assert titles.index("Tracking") == titles.index("Batch results") + 1
    assert [widget.tracking_tabs.tabText(i) for i in range(2)] == ["Tune", "Run / results"]
    assert widget.tracking_adaptive_stop.value() == 0
    assert widget.tracking_adaptive_step.value() == 0.95
    assert not widget.tracking_adaptive_step.isEnabled()
    assert 0 < widget.tracking_adaptive_step.minimum() < widget.tracking_adaptive_step.maximum() < 1
    widget.tracking_adaptive_stop.setValue(0.1)
    assert widget.tracking_adaptive_step.isEnabled()
    widget.tracking_adaptive_step.setValue(0.99)
    assert not widget.tracking_drift_correction.isChecked()
    widget.tracking_drift_correction.setChecked(True)
    widget.tracking_path.setText(str(path))
    assert widget.results_path.text() == str(path)
    widget.tracking_all_channels.setChecked(True)
    widget.tracking_memory.setValue(1)
    widget.tracking_min_length.setValue(2)
    for box in widget.tracking_ranges.values():
        box.setValue(0.3)
    widget.tracking_frames["first"].setValue(1)
    widget.tracking_frames["last"].setValue(3)
    widget.tracking_preview_button.click()
    assert widget._busy and not widget.tabs.isEnabled()
    qtbot.waitUntil(lambda: not widget._busy, timeout=30000)
    assert "Tracking preview: counts" in viewer.layers, widget.status.text()
    preview = viewer.layers["Tracking preview: counts"]
    assert isinstance(preview, Tracks)
    assert preview.metadata["configuration"]["tracking"]["adaptive_step"] == 0.99
    assert preview.metadata["configuration"]["tracking"]["drift_subtracted"]
    np.testing.assert_allclose(preview.data[:, axes.index("x") + 1], (-1.9 + 4) / 0.15)
    assert set(preview.features["frame"]) == {1, 2, 3}
    assert not path.with_name("tracks.parquet").exists()
    assert not path.with_name("msd_individual.parquet").exists()
    assert not path.with_name("tracking_analysis.pdf").exists()
    assert widget.tracking_frame_interval.value() == 0.015
    widget.tracking_run_button.click()
    qtbot.waitUntil(lambda: not widget._busy, timeout=30000)
    assert "Tracks: counts" in viewer.layers, widget.status.text()
    overlay = viewer.layers["Tracks: counts"]
    assert set(overlay.features["frame"]) == {0, 1, 2, 3, 4}
    assert overlay.features["particle"].nunique() == 3
    columns = {"t": "frame", "z": "z", "y": "y", "x": "x"}
    expected = overlay.features[[columns[a] for a in axes]].to_numpy()
    np.testing.assert_allclose(overlay.data[:, 1:], expected)
    for point in expected:
        np.testing.assert_allclose(overlay.data_to_world(point), source.data_to_world(point))
    assert path.with_name("tracks.parquet").is_file()
    saved = json.loads(path.with_name("tracking.json").read_text())
    assert saved["tracking"]["first_frame"] is None and saved["tracking"]["last_frame"] is None
    assert saved["tracking"]["frame_interval_s"] == 0.015
    assert saved["tracking"]["dimensions"] == config.fit_model
    assert saved["tracking"]["adaptive_stop_um"] == 0.1
    assert saved["tracking"]["adaptive_step"] == 0.99
    assert saved["tracking"]["drift_correction"]
    assert saved["tracking"]["drift"]["analysis"]["drift_subtracted"]
    assert path.with_name(saved["tracking"]["drift"]["diagnostics_file"]).is_file()
    for name in saved["tracking"]["analysis"]["files"]:
        assert path.with_name(name).is_file()
    assert path.with_name(saved["tracking"]["analysis"]["report_file"]).is_file()
    original = overlay.data.copy()
    viewer.layers.remove(overlay)
    widget.tracking_memory.setValue(0)
    widget.tracking_frame_interval.setValue(0.5)
    widget.tracking_adaptive_stop.setValue(0)
    widget.tracking_adaptive_step.setValue(0.8)
    widget.tracking_drift_correction.setChecked(False)
    assert not widget.tracking_adaptive_step.isEnabled()
    widget.tracking_load_button.click()
    qtbot.waitUntil(lambda: not widget._busy, timeout=10000)
    np.testing.assert_array_equal(viewer.layers["Tracks: counts"].data, original)
    assert widget.tracking_memory.value() == 1
    assert widget.tracking_frame_interval.value() == 0.015
    assert widget.tracking_adaptive_stop.value() == 0.1
    assert widget.tracking_adaptive_step.value() == 0.99
    assert widget.tracking_adaptive_step.isEnabled()
    assert widget.tracking_drift_correction.isChecked()
    # Older tracking.json files used implicit defaults for these settings.
    saved["tracking"]["schema_version"] = 1
    del saved["tracking"]["tracker"]
    del saved["tracking"]["tracker_version"]
    del saved["tracking"]["adaptive_step"]
    del saved["tracking"]["drift_correction"]
    del saved["tracking"]["drift_subtracted"]
    del saved["tracking"]["drift"]
    path.with_name("tracking.json").write_text(json.dumps(saved), encoding="utf-8")
    widget.tracking_load_button.click()
    qtbot.waitUntil(lambda: not widget._busy, timeout=10000)
    assert widget.tracking_adaptive_step.value() == 0.95
    assert widget.tracking_package.currentText() == "Trackpy"
    assert not widget.tracking_drift_correction.isChecked()
    raw_tracks = pd.read_parquet(path.with_name("tracks.parquet"))
    np.testing.assert_array_equal(viewer.layers["Tracks: counts"].features["x"], raw_tracks["x"])
    before = path.with_name("tracks.parquet").read_bytes()
    widget.tracking_min_length.setValue(100)
    widget.tracking_preview_button.click()
    qtbot.waitUntil(lambda: not widget._busy, timeout=10000)
    assert "Tracking preview: counts" not in viewer.layers
    assert "0 tracks" in widget.tracking_preview_status.text()
    assert path.with_name("tracks.parquet").read_bytes() == before
    assert widget.tabs.isEnabled() and not widget.cancel_button.isEnabled()


def test_widget_rejects_unsupported_source_and_bad_frame_range(viewer, qtbot, localizations):
    path, _ = localizations
    viewer.add_image(np.zeros((5, 12, 30, 40)), axis_labels=("t", "z", "y", "x"))
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    widget.tracking_path.setText(str(path))
    widget.tracking_frames["first"].setValue(4)
    widget.tracking_frames["last"].setValue(1)
    widget.run_tracking("preview")
    qtbot.waitUntil(lambda: not widget._busy, timeout=10000)
    assert "first tuning frame" in widget.tracking_preview_status.text()
    widget.axes.setText("czyx")
    widget.run_tracking("preview")
    assert "time-first channel image" in widget.tracking_preview_status.text()
    assert not widget._busy


@pytest.mark.skipif(sys.version_info >= (3, 15), reason="LapTrack supports Python below 3.15")
@pytest.mark.parametrize("workers", [1, 2])
def test_widget_switches_packages_runs_laptrack_and_restores_workers(
    viewer, qtbot, localizations, workers
):
    path, config = localizations
    source = viewer.add_image(
        np.zeros((5, 12, 30, 40), dtype=np.uint8),
        name="counts",
        axis_labels=("t", "z", "y", "x"),
        scale=(0.02, *config.voxel_size_zyx_um),
        translate=(0, *config.origin_zyx_um),
        units=("s", "um", "um", "um"),
        metadata={"napari_localize_psf": {"input_uri": config.input_uri, "source_channel": 0}},
    )
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    assert widget.tracking_package.currentText() == "Trackpy"
    assert widget.tracking_workers.isHidden()
    assert widget.tracking_workers.minimum() == widget.tracking_workers.value() == 1
    widget.tracking_ranges["y"].setValue(0.45)
    widget.tracking_memory.setValue(7)
    widget.tracking_adaptive_stop.setValue(2)
    widget.tracking_drift_correction.setChecked(True)
    widget.tracking_package.setCurrentText("LapTrack")
    assert widget.tracking_memory.isHidden()
    assert widget.tracking_adaptive_stop.isHidden()
    assert widget.tracking_drift_correction.isHidden()
    assert all(control.isHidden() for control in widget.tracking_ranges.values())
    assert not widget.tracking_workers.isHidden()
    widget.tracking_workers.setValue(workers)
    widget.tracking_max_distance.setValue(0.3)
    widget.tracking_gap_frames.setValue(1)
    widget.tracking_package.setCurrentText("Trackpy")
    assert widget.tracking_workers.isHidden()
    assert not widget.tracking_memory.isHidden()
    assert widget.tracking_ranges["y"].value() == 0.45
    assert widget.tracking_memory.value() == 7
    assert widget.tracking_drift_correction.isChecked()
    widget.tracking_package.setCurrentText("LapTrack")
    assert widget.tracking_workers.value() == workers
    assert widget.tracking_max_distance.value() == 0.3
    widget.tracking_path.setText(str(path))
    widget.tracking_all_channels.setChecked(True)
    widget.tracking_min_length.setValue(2)
    widget.tracking_frames["first"].setValue(1)
    widget.tracking_frames["last"].setValue(3)
    widget.run_tracking("preview")
    qtbot.waitUntil(lambda: not widget._busy, timeout=30000)
    preview = viewer.layers["Tracking preview: counts"]
    assert set(preview.features["frame"]) == {1, 2, 3}
    assert preview.metadata["configuration"]["tracking"]["workers"] == workers
    assert "x_raw" not in preview.features
    assert not path.with_name("tracks.parquet").exists()
    widget.run_tracking("full")
    qtbot.waitUntil(lambda: not widget._busy, timeout=30000)
    overlay = viewer.layers["Tracks: counts"]
    assert overlay.features["particle"].nunique() == 3
    for point in overlay.data[:, 1:]:
        np.testing.assert_allclose(overlay.data_to_world(point), source.data_to_world(point))
    original = overlay.data.copy()
    widget.tracking_package.setCurrentText("Trackpy")
    widget.tracking_workers.setValue(3)
    widget.tracking_gap_frames.setValue(0)
    widget.tracking_max_distance.setValue(2)
    widget.run_tracking("saved")
    qtbot.waitUntil(lambda: not widget._busy, timeout=10000)
    np.testing.assert_array_equal(viewer.layers["Tracks: counts"].data, original)
    assert widget.tracking_package.currentText() == "LapTrack"
    assert widget.tracking_workers.value() == workers
    assert widget.tracking_gap_frames.value() == 1
    assert widget.tracking_max_distance.value() == 0.3
    assert not widget.tracking_workers.isHidden()
