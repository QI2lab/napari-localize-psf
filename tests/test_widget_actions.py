"""Integration of real dialog actions, JSON IO, notifications, and command export."""

import json
import shlex
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile
from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import QApplication, QDialogButtonBox, QFileDialog, QWidget

from napari_localize_psf.config import LocalizationConfig
from napari_localize_psf.widget import LocalizationWidget

pytestmark = pytest.mark.integration


@pytest.fixture
def select_real_file():
    """Drive real Qt file dialogs with public buttons; bound modal waits to five seconds."""
    old_attribute = QApplication.testAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs)
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs, True)
    deadline = QTimer()
    deadline.setSingleShot(True)

    def dismiss() -> None:
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, QFileDialog):
            dialog.close()

    deadline.timeout.connect(dismiss)

    def select(path: Path | None, parent: QWidget, expected_directory: Path | None = None) -> None:
        def accept_selection() -> None:
            dialog = QApplication.activeModalWidget()
            assert isinstance(dialog, QFileDialog)
            assert dialog.parentWidget() is parent
            if expected_directory is not None:
                assert Path(dialog.directory().absolutePath()) == expected_directory
            buttons = dialog.findChild(QDialogButtonBox)
            if path is None:
                buttons.button(QDialogButtonBox.StandardButton.Cancel).click()
                return
            dialog.setDirectory(str(path.parent))
            dialog.selectFile(path.name)
            standard = (
                QDialogButtonBox.StandardButton.Save
                if dialog.acceptMode() == QFileDialog.AcceptMode.AcceptSave
                else QDialogButtonBox.StandardButton.Open
            )
            buttons.button(standard).click()

        deadline.start(5000)
        QTimer.singleShot(0, accept_selection)

    try:
        yield select
    finally:
        deadline.stop()
        deadline.deleteLater()
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs, old_attribute)


@pytest.mark.parametrize(
    "weights",
    [
        "v1.0-alldata-ufish_c32.onnx",
        "v1.0-alldata-ufish_c32.pth",
        "finetune_models/v1.0.1-suntag_model.onnx",
        "finetune_models/v1.0.1-MERFISH_model.pth",
        "custom trained weights.pth",
    ],
)
def test_real_json_dialogs_are_parented_and_roundtrip(
    viewer, qtbot, tmp_path, select_real_file, weights
):
    viewer.add_image(np.ones((5, 11, 13)), units="um")
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    path = tmp_path / "settings.json"
    assert widget.weights.isEditable() and widget.weights.count() == 13
    assert widget.weights.currentText() == LocalizationConfig().ufish_weights
    assert widget.weights.currentText() == "finetune_models/v1.0.1-suntag_model.pth"
    assert widget.threshold.value() == LocalizationConfig().intensity_threshold == 0.1
    assert widget.median_filter.isChecked() and widget.exclude_edges.isChecked()
    assert widget.edge_margin.value() == 1 and widget.edge_margin.isEnabled()
    fit_page = widget.tabs.widget(2)
    for axis, value in zip("zyx", (3.0, 1.5, 1.5), strict=True):
        assert fit_page.isAncestorOf(widget.fit_roi[axis])
        widget.fit_roi[axis].setValue(value)
    widget.median_filter.setChecked(False)
    widget.weights.setCurrentText(weights)
    widget.exclude_edges.setChecked(False)
    widget.edge_margin.setValue(3)
    widget.collapse_priors.setChecked(False)
    crop = (1, 4, 2, 9, 3, 11)
    for i in range(3):
        for j in (0, 1):
            widget.geometry.item(i, j).setText(str(crop[2 * i + j]))
    widget.amplitude_min.setText("150")
    widget.amplitude_max.setText("5000")
    widget.fit_covariance.setCurrentText("Pass")
    widget.fit_convergence.setCurrentText("Fail")
    widget._show_json()
    assert json.loads(widget.config_view.toPlainText())["fit_model"] == "3d"
    widget._copy_json()
    assert json.loads(QApplication.clipboard().text())["fit_model"] == "3d"
    select_real_file(path, widget)
    widget._save_json()
    assert LocalizationConfig.load(path).intensity_threshold == 0.1
    assert not LocalizationConfig.load(path).ufish_median_filter
    assert LocalizationConfig.load(path).ufish_weights == weights
    assert not LocalizationConfig.load(path).exclude_edge_centroids
    assert LocalizationConfig.load(path).edge_margin_px == 3
    assert not LocalizationConfig.load(path).collapse_close_priors
    assert LocalizationConfig.load(path).fit_filters == widget.current_config().fit_filters
    assert LocalizationConfig.load(path).return_covariance
    assert LocalizationConfig.load(path).fit_roi_size_um == (3.0, 1.5, 1.5)
    assert LocalizationConfig.load(path).crop_zyx_px == crop
    assert json.loads(path.read_text())["crop_zyx_px"] == list(crop)
    widget.fit_roi["z"].setValue(1.0)
    widget.threshold.setValue(0.7)
    widget.median_filter.setChecked(True)
    widget.weights.setCurrentText(LocalizationConfig().ufish_weights)
    widget.exclude_edges.setChecked(True)
    widget.edge_margin.setValue(1)
    widget.collapse_priors.setChecked(True)
    widget.geometry.item(1, 0).setText("0")
    widget._reset_fit_filters()
    select_real_file(path, widget)
    widget._load_json()
    assert widget.current_config().intensity_threshold == 0.1
    assert not widget.median_filter.isChecked()
    assert widget.weights.currentText() == weights
    assert widget.weights.count() == 13
    assert not widget.exclude_edges.isChecked() and not widget.edge_margin.isEnabled()
    assert widget.edge_margin.value() == 3
    assert not widget.collapse_priors.isChecked()
    assert widget.amplitude_min.text() == "150.0"
    assert widget.amplitude_max.text() == "5000.0"
    assert widget.fit_covariance.currentText() == "Pass"
    assert widget.fit_convergence.currentText() == "Fail"
    assert widget._config_path == path
    assert tuple(box.value() for box in widget.fit_roi.values()) == (3.0, 1.5, 1.5)
    assert (
        widget.current_config().crop_zyx_px == widget.current_config().preview.crop_zyx_px == crop
    )
    widget.model.setCurrentText("Symmetric 2D Gaussian")
    assert not widget.fit_roi["z"].isEnabled()
    assert widget.fit_roi["y"].isEnabled() and widget.fit_roi["x"].isEnabled()
    widget.model.setCurrentText("3D Gaussian")
    assert widget.fit_roi["z"].isEnabled()


def test_fit_filter_controls_validate_without_starting_gpu_work(viewer, qtbot):
    viewer.add_image(np.ones((5, 11, 13)), units="um")
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    assert "Fit filters" in [widget.tabs.tabText(i) for i in range(widget.tabs.count())]
    assert widget.collapse_priors.isChecked()
    widget.amplitude_min.setText("200")
    widget.amplitude_max.setText("100")
    widget.amplitude_max.editingFinished.emit()
    assert "Minimum amplitude" in widget.fit_filter_status.text()
    with pytest.raises(ValueError, match="Minimum amplitude"):
        widget.current_config()
    widget.amplitude_max.setText("invalid")
    widget.amplitude_max.editingFinished.emit()
    assert "invalid" in widget.fit_filter_status.text()
    widget._reset_fit_filters()
    widget.fit_covariance.setCurrentText("Fail")
    assert widget.covariance.isChecked()
    assert widget.current_config().fit_filters.covariance == "fail"
    widget.covariance.setChecked(False)
    with pytest.raises(ValueError, match="return_covariance"):
        widget.current_config()
    widget._reset_fit_filters()
    assert widget.current_config().fit_filters.amplitude_min is None
    assert widget.current_config().fit_filters.amplitude_max is None
    assert widget.current_config().fit_filters.convergence == "all"
    assert widget.current_config().fit_filters.covariance == "all"
    assert widget._worker is None and not widget._busy


def test_real_tiff_dialog_reads_through_upstream_reader(viewer, qtbot, tmp_path, select_real_file):
    path = tmp_path / "image.ome.tif"
    tifffile.imwrite(
        path,
        np.ones((5, 11, 13), np.uint16),
        ome=True,
        photometric="minisblack",
        metadata={"axes": "ZYX"},
    )
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    select_real_file(path, widget)
    widget._choose_tiff()
    assert len(viewer.layers) == 1
    assert viewer.layers[0].source.reader_plugin == "napari-localize-psf"
    assert Path(widget.path.text()) == path
    for control in (widget.output, widget.results_path, widget.tracking_path):
        assert control.text() == str(tmp_path)
    widget.manual.setChecked(True)
    config_path = tmp_path / "first-settings.json"
    select_real_file(config_path, widget, expected_directory=tmp_path)
    widget._save_json()
    before = config_path.read_bytes()
    widget.output.setText(str(tmp_path / "custom-output"))
    widget.results_path.setText(str(tmp_path / "custom-results.parquet"))
    other = tmp_path / "next.ome.tiff"
    tifffile.imwrite(
        other,
        np.ones((5, 11, 13), np.uint16),
        ome=True,
        photometric="minisblack",
        metadata={"axes": "ZYX"},
    )
    select_real_file(other, widget, expected_directory=tmp_path)
    widget._choose_tiff()
    for control in (widget.output, widget.results_path, widget.tracking_path):
        assert control.text() == str(tmp_path)
    assert widget._config_path is None
    assert config_path.read_bytes() == before


def test_invalid_actions_show_errors_without_starting_workers(viewer, qtbot):
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    widget.run_detection()
    assert "Select an image" in widget.status.text()
    widget._apply_optics()
    assert "Select an image" in widget.status.text()
    viewer.add_image(np.ones((5, 11, 13)), units="um")
    widget.run_fitting()
    assert "Preview U-FISH priors" in widget.status.text()
    widget._copy_batch_command()
    assert "Save JSON" in widget.status.text()
    widget.parameters.item(4, 0).setText("-1")
    widget._show_json()
    assert "physical lower bound" in widget.status.text()
    assert not widget._busy


def test_copy_command_quotes_paths_and_saves_current_settings(
    viewer, qtbot, tmp_path, select_real_file
):
    image_path = tmp_path / "sample's counts & spots.ome.tif"
    tifffile.imwrite(
        image_path,
        np.ones((5, 11, 13), np.uint16),
        ome=True,
        photometric="minisblack",
        metadata={"axes": "ZYX"},
    )
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    widget.path.setText(str(image_path))
    widget._open()
    widget.manual.setChecked(True)
    config_path = tmp_path / "settings with spaces.json"
    select_real_file(config_path, widget, expected_directory=tmp_path)
    widget._save_json()
    widget.threshold.setValue(0.65)
    widget.median_filter.setChecked(True)
    widget.weights.setCurrentIndex(widget.weights.findText("finetune_models/v1.0.1-CISH_model.pth"))
    output = tmp_path / "fit's results & diagnostics"
    widget.output.setText(str(output))
    qtbot.mouseClick(widget.batch_button, Qt.MouseButton.LeftButton)
    command = widget.command_view.toPlainText()
    assert command == QApplication.clipboard().text()
    if sys.platform == "win32":
        assert command.startswith("& '")
        assert "sample''s counts & spots.ome.tif" in command
        assert "fit''s results & diagnostics" in command
    else:
        assert shlex.split(command) == [
            sys.executable,
            "-I",
            "-m",
            "localize_psf.batch",
            str(image_path),
            "--metadata",
            str(config_path),
            "--output-dir",
            str(output),
        ]
    assert LocalizationConfig.load(config_path).intensity_threshold == 0.65
    assert LocalizationConfig.load(config_path).ufish_median_filter
    assert (
        LocalizationConfig.load(config_path).ufish_weights
        == "finetune_models/v1.0.1-CISH_model.pth"
    )
    assert set(tmp_path.iterdir()) == {image_path, config_path}
    assert not output.exists()
    assert not widget._busy
    assert widget.tabs.isEnabled()
    assert not widget.cancel_button.isEnabled()


@pytest.mark.parametrize(
    "action",
    [
        "_choose_tiff",
        "_choose_zarr",
        "_choose_weights",
        "_save_json",
        "_load_json",
        "_choose_results",
    ],
)
def test_cancelled_dialog_keeps_current_settings(viewer, qtbot, select_real_file, action):
    viewer.add_image(np.ones((5, 11, 13)), units="um")
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    before = widget.current_config()
    select_real_file(None, widget)
    getattr(widget, action)()
    assert widget.current_config() == before
    assert widget._config_path is None
    assert len(viewer.layers) == 1


def test_results_dialog_selects_file_without_opening_an_image(
    viewer, qtbot, tmp_path, select_real_file
):
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    path = tmp_path / "localizations.parquet"
    path.touch()
    select_real_file(path, widget)
    widget._choose_results()
    assert Path(widget.results_path.text()) == path
    assert not widget.results_button.isEnabled()
    assert widget._worker is None and len(viewer.layers) == 0


def test_invalid_json_load_reports_error_and_retains_controls(
    viewer, qtbot, tmp_path, select_real_file
):
    viewer.add_image(np.ones((5, 11, 13)), units="um")
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    before = widget.current_config()
    path = tmp_path / "invalid.json"
    path.write_text("{", encoding="utf-8")
    select_real_file(path, widget)
    widget._load_json()
    assert "Invalid JSON" in widget.status.text()
    assert widget.current_config() == before
    assert widget._config_path is None


def test_invalid_axis_labels_prevent_preview_and_export(viewer, qtbot):
    viewer.add_image(np.ones((5, 11, 13)), units="um")
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    widget.axes.setText("zzx")
    widget.axes.editingFinished.emit()
    assert "unique axis label" in widget.calibration_status.text()
    widget.run_detection()
    widget._copy_json()
    assert "manual calibration" in widget.status.text()
    assert not widget._busy


@pytest.mark.parametrize("suffix", [".pth", ".onnx"])
def test_local_weights_dialog_selects_checkpoint(viewer, qtbot, tmp_path, select_real_file, suffix):
    viewer.add_image(np.ones((5, 11, 13)), units="um")
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    weights = tmp_path / f"custom weights{suffix}"
    weights.touch()
    select_real_file(weights, widget)
    widget._choose_weights()
    assert Path(widget.weights.currentText()) == weights
    assert Path(widget.current_config().ufish_weights) == weights
    assert widget.weights.count() == 13
    assert not widget._busy and widget._worker is None


@pytest.mark.parametrize(
    "label,dimensions,psf",
    [
        ("3D Gaussian", "3d", "gaussian"),
        ("Symmetric 2D Gaussian", "2d", "gaussian"),
        ("Asymmetric 2D Gaussian", "2d", "asymmetric_gaussian"),
        ("Tilted 3D Gaussian", "3d", "tilted_gaussian"),
    ],
)
def test_gaussian_choices_roundtrip_through_real_json_dialogs(
    viewer, qtbot, tmp_path, select_real_file, label, dimensions, psf
):
    viewer.add_image(np.ones((5, 11, 13)), units="um")
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    assert widget.model.count() == 4
    widget.model.setCurrentText(label)
    config = widget.current_config()
    assert config.fit_model == dimensions and config.psf_model == psf
    assert widget.parameters.isRowHidden(3) == (dimensions == "2d")
    assert widget.parameters.isRowHidden(5) == (dimensions == "2d")
    assert widget.fit_roi["z"].isEnabled() == (dimensions == "3d")
    assert widget.tilt_status.isHidden() == (psf != "tilted_gaussian")
    path = tmp_path / "settings.json"
    select_real_file(path, widget)
    widget._save_json()
    assert LocalizationConfig.load(path) == config
    widget.model.setCurrentText("Symmetric 2D Gaussian" if dimensions == "3d" else "3D Gaussian")
    select_real_file(path, widget)
    widget._load_json()
    assert widget.model.currentText() == label
    assert widget.current_config() == config
    assert json.loads(widget.config_view.toPlainText())["psf_model"] == psf
    assert not widget._busy and widget._worker is None
