"""Real CUDA integration tests of production U-FISH and bounded localization."""

import shutil

import numpy as np
import pytest
from localize_psf.processing import fit_filter_mask, fit_spots, optical_parameters
from napari.utils.transforms import Affine
from qtpy.QtCore import Qt
from simulator import bead_image, gaussian_image

from napari_localize_psf.config import LocalizationConfig, PreviewSettings
from napari_localize_psf.data import prepare_preview

pytestmark = [pytest.mark.integration, pytest.mark.gpu]


@pytest.mark.parametrize("plane", [True, False])
def test_fit_window_controls_update_cached_ufish_centroids(viewer, qtbot, plane):
    from napari_localize_psf.data import fit_window_rectangles
    from napari_localize_psf.widget import LocalizationWidget

    image, _, spacing, origin = gaussian_image(plane)
    viewer.add_image(
        image[0] * 100 if plane else image * 100,
        scale=spacing[1:] if plane else spacing,
        translate=origin[1:] if plane else origin,
        axis_labels=tuple("yx" if plane else "zyx"),
        units="um",
    )
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    widget.run_detection()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._detection is not None and len(widget._detection[0]), widget.status.text()
    detection, preview = widget._detection, widget._preview
    assert len(viewer.layers["U-FISH fit windows"].data) == len(detection[0])
    widget.fit_roi["y"].setValue(1.1)
    widget.fit_roi["x"].setValue(1.9)
    expected = fit_window_rectangles(detection[0], preview[0].shape, widget.current_config())
    np.testing.assert_allclose(viewer.layers["U-FISH fit windows"].data, expected)
    assert widget._detection is detection and widget._preview is preview
    assert not widget._busy
    widget.show_fit_windows.setChecked(False)
    assert "U-FISH fit windows" not in viewer.layers
    widget.show_fit_windows.setChecked(True)
    np.testing.assert_allclose(viewer.layers["U-FISH fit windows"].data, expected)
    widget.threshold.setValue(1e9)
    assert "U-FISH fit windows" not in viewer.layers
    widget.run_detection()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._detection is not None, widget.status.text()
    assert not len(widget._detection[0])
    assert not len(viewer.layers["U-FISH fit windows"].data)


def test_asymmetric_2d_selector_keeps_priors_and_exports_matching_batch_model(viewer, qtbot):
    import json

    from localize_psf.fit_psf import gaussian3d_asymmetric_pixelated
    from localize_psf.localize import get_coords
    from localize_psf.workflow import localize_ufish_prior

    from napari_localize_psf.widget import LocalizationWidget

    spacing, origin = (0.2, 0.1, 0.1), (-2.0, 3.0, -4.0)
    coordinates = get_coords((1, 41, 43), spacing, origin=origin)
    center = np.asarray(origin) + np.array([0, 20.2, 21.4]) * spacing
    image = (
        gaussian3d_asymmetric_pixelated()
        .model(coordinates, [10000, *center[::-1], 0.14, 0.24, 1, 5])
        .astype(np.float32)
    )
    viewer.add_image(image, scale=spacing, translate=origin, units="um", axis_labels=tuple("zyx"))
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    widget.model.setCurrentText("Symmetric 2D Gaussian")
    widget.weights.setCurrentText("finetune_models/v1.0.1-suntag_model.onnx")
    widget.median_filter.setChecked(False)
    widget.solver["max_number_iterations"].setValue(500)
    widget.run_detection()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._detection is not None and len(widget._detection[0]), widget.status.text()
    detection, preview = widget._detection, widget._preview
    widget.run_fitting()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._fit_layer is not None, widget.status.text()
    assert len(widget._fit_layer.metadata["parameter_names"]) == 7

    widget.model.setCurrentText("Asymmetric 2D Gaussian")
    assert widget._detection is detection and widget._preview is preview
    assert widget._fit_layer is None
    widget.run_fitting()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    layer = widget._fit_layer
    assert layer is not None, widget.status.text()
    names = layer.metadata["parameter_names"]
    assert len(names) == 8 and {"sx", "sy"} <= set(names)
    assert layer.metadata["configuration"]["psf_model"] == "asymmetric_gaussian"
    parameters = layer.features[list(names)].to_numpy()
    nearest = np.argmin(np.linalg.norm(parameters[:, (3, 2, 1)] - center, axis=1))
    assert layer.features.success.iloc[nearest]
    np.testing.assert_allclose(parameters[nearest, 4:6], [0.14, 0.24], atol=0.003)
    widget.amplitude_min.setText("100")
    widget.amplitude_min.editingFinished.emit()
    assert layer.shown[nearest]

    widget._show_json()
    exported = LocalizationConfig.model_validate_json(widget.config_view.toPlainText())
    assert exported.fit_model == "2d" and exported.psf_model == "asymmetric_gaussian"
    assert exported.ufish_weights.endswith(".onnx")
    assert (
        json.loads(widget.config_view.toPlainText())["fit_parameters"]
        == (exported.model_dump(mode="json")["fit_parameters"])
    )
    batch = localize_ufish_prior(image, exported)
    assert tuple(batch["parameter_names"]) == tuple(names)
    np.testing.assert_allclose(batch["fit_params"], parameters, rtol=0.001, atol=0.003)


def test_tilt_calibration_is_automatic_and_exported_with_native_fit_features(viewer, qtbot):
    from napari_localize_psf.widget import LocalizationWidget

    angle = -0.18
    image, _, spacing, origin = bead_image(tilt_yz_rad=angle)
    image = np.random.default_rng(71).poisson(image * 10).astype(np.float32)
    source = viewer.add_image(image, scale=spacing, translate=origin, units="um")
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    for axis, size in zip("zyx", (2.3, 1.5, 1.5), strict=True):
        widget.fit_roi[axis].setValue(size)
    widget.solver["max_number_iterations"].setValue(500)
    widget.covariance.setChecked(True)
    widget.run_detection()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._detection is not None, widget.status.text()
    priors = widget._detection
    widget.model.setCurrentText("Tilted 3D Gaussian")
    assert widget._detection is priors
    widget.run_fitting()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._fit_layer is not None, widget.status.text()
    fitted = widget._fit_layer
    names = fitted.metadata["parameter_names"]
    assert len(names) == 11 and "theta" in names
    calibrated = widget.current_config().psf_tilt_yz_rad
    assert calibrated == pytest.approx(angle, abs=0.06)
    np.testing.assert_allclose(fitted.features["theta"], calibrated, atol=1e-6)
    assert "roi_truncated" in fitted.features
    assert "Calibrated" in widget.tilt_status.text()
    widget.fit_covariance.setCurrentText("Pass")
    expected = fit_filter_mask(
        fitted.features[list(names)].to_numpy(),
        fitted.features.success.to_numpy(),
        fitted.features.covariance_valid.to_numpy(),
        widget.current_config().fit_filters,
        collapse_distance_zyx_um=fitted.metadata["collapse_distance_zyx_um"],
    )
    np.testing.assert_array_equal(fitted.shown, expected)
    assert expected.any()
    widget.run_psf_analysis()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._psf_result is not None, widget.psf_status.text()
    widget._show_json()
    assert '"psf_model": "tilted_gaussian"' in widget.config_view.toPlainText()
    source.translate = (0, 0, 0)
    assert widget.current_config().psf_tilt_yz_rad is None


def test_optional_psf_analysis_uses_current_accepted_gpu_preview(viewer, qtbot):
    from napari_localize_psf.widget import LocalizationWidget

    image, _, spacing, origin = bead_image()
    source = viewer.add_image(
        np.stack([image * 100, image * 125]),
        axis_labels=("t", "z", "y", "x"),
        scale=(1, *spacing),
        translate=(0, *origin),
        units=("s", "um", "um", "um"),
    )
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    config = widget.current_config().model_copy(
        update={
            "fit_roi_size_um": (1.8, 1.5, 1.5),
            "preview": PreviewSettings(axes="tzyx", timepoint=1, crop_zyx_px=(2, 23, 3, 68, 4, 69)),
        }
    )
    widget.apply_config(config)
    widget.run_detection()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._detection is not None, widget.status.text()
    assert not widget.psf_button.isEnabled() and widget._psf_result is None
    widget.run_fitting()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    fitted = viewer.layers["Gaussian fits"]
    assert widget.psf_button.isEnabled(), widget.status.text()
    assert widget._psf_result is None  # Analysis never runs automatically.
    widget.amplitude_max.setText("30000")
    widget.amplitude_max.editingFinished.emit()
    expected = fitted.features.copy()
    accepted = expected["success"] & expected["filter_pass"]
    assert 3 <= accepted.sum() < len(expected)
    for axis, size in zip("zyx", (8, 14, 14), strict=True):
        widget.psf_roi[axis].setValue(size)
    layer_count = len(viewer.layers)
    widget.psf_button.click()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    result = widget._psf_result
    assert result is not None, widget.psf_status.text()
    volume = result["volume_results"][0, 0]
    assert volume["average_psf"].shape == (9, 15, 15)
    assert volume["focus"]["available"]
    assert len(volume["focus"]["residual_after_plane_um"]) == accepted.sum()
    assert result["metadata"]["origin_zyx_um"] == widget._preview[1]
    assert widget.psf_plots.count() == 4
    assert len(viewer.layers) == layer_count and viewer.layers["Gaussian fits"] == fitted
    assert fitted.features.equals(expected)
    widget.psf_roi["x"].setValue(17)
    assert widget._psf_result is None and not widget.psf_plots.count()
    widget.psf_button.click()
    widget.cancel()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._psf_result is None
    widget.amplitude_min.setText("1e9")
    widget.amplitude_min.editingFinished.emit()
    assert not widget.psf_button.isEnabled()
    widget._reset_fit_filters()
    assert widget.psf_button.isEnabled() and widget._psf_result is None
    widget.psf_button.click()
    source.translate = (0, -3, 4, -5)
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._psf_result is None and not widget.psf_button.isEnabled()
    assert "Result discarded" in widget.status.text()


@pytest.mark.parametrize("geometry", ["volume", "plane", "xy"])
def test_async_dock_detection_fitting_and_overlay_alignment(viewer, qtbot, tmp_path, geometry):
    from napari_localize_psf.widget import LocalizationWidget

    plane = geometry != "volume"
    image, truth, spacing, origin = gaussian_image(plane)
    # A real time axis exercises selection and crop offsets in display coordinates.
    data = image[0] * 100 if geometry == "xy" else np.stack([image * 100, image * 125])
    source = viewer.add_image(
        data,
        axis_labels=("y", "x") if geometry == "xy" else ("t", "z", "y", "x"),
        scale=spacing[1:] if geometry == "xy" else (1, *spacing),
        translate=origin[1:] if geometry == "xy" else (0, *origin),
        units=("um", "um") if geometry == "xy" else ("s", "um", "um", "um"),
        affine=Affine(translate=(7, -9) if geometry == "xy" else (0.05, 5, 7, -9)),
    )
    config = LocalizationConfig(
        fit_model="2d" if plane else "3d",
        voxel_size_zyx_um=spacing,
        origin_zyx_um=origin,
        fit_roi_size_um=(1.8, 1.5, 1.5),
        blend_3d=not plane,
        ufish_median_filter=True,
        return_covariance=True,
        preview=PreviewSettings(
            axes="yx" if geometry == "xy" else "tzyx",
            timepoint=0 if geometry == "xy" else 1,
            crop_zyx_px=(0 if plane else 3, 1 if plane else 22, 3, 38, 4, 40),
        ),
    )
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    if geometry == "xy":
        assert widget.model.currentText() == "Symmetric 2D Gaussian"
    widget.apply_config(config)
    assert widget.median_filter.isChecked()
    widget.run_detection()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert "U-FISH priors" in viewer.layers, widget.status.text()
    assert widget._detection is not None and len(widget._detection[0]) > 0
    original_preview = widget._preview
    filtered_enhancement = widget._detection[1]
    widget.median_filter.setChecked(False)
    assert widget._detection is None
    widget.median_filter.setChecked(True)
    widget.run_detection()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._preview is original_preview
    assert widget._detection is not None, widget.status.text()
    assert widget._detection[1] is filtered_enhancement
    enhanced = viewer.layers["U-FISH enhancement"]
    offset = np.array([3, 4] if geometry == "xy" else [1, 0 if plane else 3, 3, 4])
    np.testing.assert_allclose(
        enhanced.data_to_world(np.zeros(source.ndim)), source.data_to_world(offset)
    )
    np.testing.assert_allclose(enhanced.scale, source.scale)
    np.testing.assert_allclose(enhanced.affine.affine_matrix, source.affine.affine_matrix)
    for pixel in np.eye(source.ndim):
        np.testing.assert_allclose(
            enhanced.data_to_world(pixel), source.data_to_world(offset + pixel)
        )
    priors = viewer.layers["U-FISH priors"]
    np.testing.assert_allclose(priors.scale, source.scale)
    np.testing.assert_allclose(priors.affine.affine_matrix, source.affine.affine_matrix)
    np.testing.assert_allclose(
        priors.data_to_world(priors.data[0]), source.data_to_world(priors.data[0])
    )
    # Switch real weights through the editable dropdown without downloading another model.
    weights = tmp_path / "custom weights.pth"
    shutil.copyfile(widget.detector._detector.weight_path, weights)
    previous_enhancement = widget._detection[1]
    widget.weights.setCurrentText(str(weights))
    assert widget._detection is None and not widget._busy
    widget.run_detection()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._detection is not None, widget.status.text()
    assert widget.detector._detector.weight_path == str(weights)
    assert widget._detection[1] is not previous_enhancement
    cached_enhancement = widget._detection[1]
    collapsed = widget._detection[0].copy()
    widget.collapse_priors.setChecked(False)
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._detection[1] is cached_enhancement
    assert len(widget._detection[0]) >= len(collapsed)
    widget.collapse_priors.setChecked(True)
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._detection[1] is cached_enhancement
    np.testing.assert_array_equal(widget._detection[0], collapsed)
    wavelength = widget.optics["wavelength_um"].value()
    widget.optics["wavelength_um"].setValue(wavelength / 2)
    assert widget._detection is None
    widget.optics["wavelength_um"].editingFinished.emit()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._detection[1] is cached_enhancement
    assert len(widget._detection[0]) >= len(collapsed)
    widget.optics["wavelength_um"].setValue(wavelength)
    widget.optics["wavelength_um"].editingFinished.emit()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    np.testing.assert_array_equal(widget._detection[0], collapsed)
    widget.exclude_edges.setChecked(True)
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._detection[1] is cached_enhancement
    widget.edge_margin.setValue(3)
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._detection[1] is cached_enhancement
    assert widget.current_config().exclude_edge_centroids
    points = widget._detection[0]
    assert len(points)
    for axis in range(1 if plane else 0, 3):
        assert points[:, axis].min() >= 3
        assert points[:, axis].max() <= widget._preview[0].shape[axis] - 4
    assert viewer.layers["U-FISH priors"] is not priors
    assert viewer.layers["U-FISH enhancement"] is not enhanced
    widget.run_fitting()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert "Gaussian fits" in viewer.layers, widget.status.text()
    fitted = viewer.layers["Gaussian fits"]
    assert len(fitted.data) == len(points)
    assert fitted.metadata["configuration"]["exclude_edge_centroids"]
    assert fitted.metadata["configuration"]["edge_margin_px"] == 3
    assert fitted.features["success"].any()
    assert "covariance_valid" in fitted.features
    assert (
        fitted.metadata["collapse_distance_zyx_um"]
        == optical_parameters(widget.current_config())["collapse_distance_zyx_um"]
    )
    nearest = np.asarray(fitted.features[["cz", "cy", "cx"]])
    assert np.min(np.linalg.norm(nearest - truth[[3, 2, 1]], axis=1)) < 0.05
    assert fitted.metadata["configuration"]["fit_model"] == config.fit_model
    assert fitted.metadata["configuration"]["ufish_median_filter"]
    assert fitted.metadata["configuration"]["ufish_weights"] == str(weights)
    if plane:
        np.testing.assert_allclose(fitted.features["cz"], origin[0])
        np.testing.assert_allclose(fitted.features["sz"], 1)
    coordinates = fitted.data.copy()
    amplitude = np.asarray(fitted.features["amp"])
    minimum, maximum = np.quantile(amplitude, [0.25, 0.75])
    widget.amplitude_min.setText(repr(float(minimum)))
    widget.amplitude_max.setText(repr(float(maximum)))
    widget.amplitude_max.editingFinished.emit()
    expected = fit_filter_mask(
        fitted.features[list(widget.parameter_names)].to_numpy(),
        fitted.features["success"].to_numpy(),
        fitted.features["covariance_valid"].to_numpy(),
        widget.current_config().fit_filters,
        collapse_distance_zyx_um=fitted.metadata["collapse_distance_zyx_um"],
    )
    np.testing.assert_array_equal(fitted.shown, expected)
    for convergence in ("Pass", "Fail", "All"):
        widget.fit_convergence.setCurrentText(convergence)
        for covariance in ("Pass", "Fail", "All"):
            widget.fit_covariance.setCurrentText(covariance)
            expected = fit_filter_mask(
                fitted.features[list(widget.parameter_names)].to_numpy(),
                fitted.features["success"].to_numpy(),
                fitted.features["covariance_valid"].to_numpy(),
                widget.current_config().fit_filters,
                collapse_distance_zyx_um=fitted.metadata["collapse_distance_zyx_um"],
            )
            np.testing.assert_array_equal(fitted.shown, expected)
            np.testing.assert_array_equal(fitted.features["filter_pass"], expected)
            assert (
                fitted.metadata["configuration"]["fit_filters"]
                == widget.current_config().fit_filters.model_dump()
            )
            assert not widget._busy and widget._worker is None
            assert viewer.layers["Gaussian fits"] == fitted
    np.testing.assert_array_equal(fitted.data, coordinates)
    widget._reset_fit_filters()
    np.testing.assert_array_equal(
        fitted.shown,
        fit_filter_mask(
            fitted.features[list(widget.parameter_names)].to_numpy(),
            fitted.features["success"].to_numpy(),
            fitted.features["covariance_valid"].to_numpy(),
            widget.current_config().fit_filters,
            collapse_distance_zyx_um=fitted.metadata["collapse_distance_zyx_um"],
        ),
    )
    widget.covariance.setChecked(False)
    widget.run_fitting()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert viewer.layers["Gaussian fits"] is not fitted
    assert sum(layer.name == "Gaussian fits" for layer in viewer.layers) == 1
    without_covariance = viewer.layers["Gaussian fits"]
    assert "covariance_valid" not in without_covariance.features
    widget.fit_covariance.setCurrentText("Pass")
    assert widget.covariance.isChecked()
    assert not without_covariance.shown.any()
    assert "not computed" in widget.fit_filter_status.text()
    widget.fit_covariance.setCurrentText("Fail")
    assert not without_covariance.shown.any()
    widget._reset_fit_filters()
    np.testing.assert_array_equal(
        without_covariance.shown,
        fit_filter_mask(
            without_covariance.features[list(widget.parameter_names)].to_numpy(),
            without_covariance.features["success"].to_numpy(),
            None,
            widget.current_config().fit_filters,
            collapse_distance_zyx_um=without_covariance.metadata["collapse_distance_zyx_um"],
        ),
    )


def test_real_fit_worker_publishes_one_fit_for_converging_candidates(viewer, qtbot):
    from napari_localize_psf.widget import LocalizationWidget

    image, truth, spacing, origin = gaussian_image()
    source = viewer.add_image(image, scale=spacing, translate=origin, units="um")
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    config = widget.current_config().model_copy(
        update={"fit_roi_size_um": (1.8, 1.2, 1.2), "roi_batch_size": 1}
    )
    widget.apply_config(config)
    preview = prepare_preview(source, config)
    # Simulated input coordinates exercise the real fitter and production Qt
    # worker/publication path without replacing detection or fitting backends.
    center = (truth[[3, 2, 1]] - origin) / spacing
    priors = np.repeat(center[None], 2, axis=0)
    priors[:, 2] += [-2.5, 2.5]

    def compute():
        return preview, fit_spots(preview[0], priors, config, origin_zyx_um=preview[1]), config

    widget._start(compute, "GPUfit")
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    fitted = viewer.layers["Gaussian fits"]
    assert len(fitted.data) == 2
    assert fitted.shown.sum() == 1
    assert fitted.features["filter_pass"].sum() == 1
    assert widget.fit_filter_status.text() == "Showing 1 / 2 fits."
    widget.amplitude_max.setText(str(float(fitted.features["amp"].min())))
    widget.amplitude_max.editingFinished.emit()
    assert fitted.shown.sum() == 1
    widget._reset_fit_filters()
    assert fitted.shown.sum() == 1


def test_fit_filters_handle_an_empty_production_preview(viewer, qtbot):
    from napari_localize_psf.widget import LocalizationWidget

    image, _, spacing, origin = gaussian_image()
    viewer.add_image(image, scale=spacing, translate=origin, units="um")
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    widget.threshold.setValue(1e9)
    widget.run_detection()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._detection is not None and len(widget._detection[0]) == 0
    widget.run_fitting()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    fitted = viewer.layers["Gaussian fits"]
    assert not len(fitted.data)
    assert "amp" in fitted.features and "filter_pass" in fitted.features
    widget.amplitude_min.setText("1")
    widget.amplitude_min.editingFinished.emit()
    assert widget.fit_filter_status.text() == "Showing 0 / 0 fits."


def test_closing_during_real_inference_cancels_publication_and_releases_model(viewer, qtbot):
    from napari_localize_psf.widget import LocalizationWidget

    image, _, spacing, origin = gaussian_image()
    viewer.add_image(image * 100, scale=spacing, translate=origin, units="um")
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    widget.run_detection()
    assert widget._busy
    widget._copy_batch_command()
    assert "Finish the current preview" in widget.status.text()
    widget.close()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._closing
    assert widget.detector._detector is None
    assert widget._preview is None and widget._detection is None
    assert "U-FISH priors" not in viewer.layers


@pytest.mark.parametrize("action", ["cancel", "scale", "data", "remove_dock"])
def test_active_preview_discards_cancelled_or_changed_sources(viewer, qtbot, action):
    image, _, spacing, origin = gaussian_image()
    source = viewer.add_image(image * 100, scale=spacing, translate=origin, units="um")
    _, widget = viewer.window.add_plugin_dock_widget("napari-localize-psf")
    widget.run_detection()
    worker = widget._worker
    assert widget._busy
    # Starting another preview must retain the currently owned production worker.
    widget.run_detection()
    assert widget._worker is worker
    if action == "cancel":
        qtbot.mouseClick(widget.cancel_button, Qt.MouseButton.LeftButton)
    elif action == "scale":
        source.scale = (0.3, 0.1, 0.1)
    elif action == "data":
        source.data = image * 125
    else:
        viewer.window.remove_dock_widget(widget)
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._preview is None and widget._detection is None
    assert "U-FISH priors" not in viewer.layers
    assert "U-FISH enhancement" not in viewer.layers
    if action in {"scale", "data"}:
        assert "Result discarded" in widget.status.text()
        assert widget.tabs.isEnabled()
    elif action == "remove_dock":
        assert widget._closing and widget._detached
        assert widget.detector._detector is None


def test_source_edits_invalidate_existing_priors_and_refresh_calibration(viewer, qtbot):
    from napari_localize_psf.widget import LocalizationWidget

    image, _, spacing, origin = gaussian_image()
    source = viewer.add_image(image * 100, scale=spacing, translate=origin, units="um")
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    widget.run_detection()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    assert widget._detection is not None
    source.translate = (-3, 4, -5)
    assert widget._preview is None and widget._detection is None
    assert widget.current_config().origin_zyx_um == (-3, 4, -5)
    widget.run_fitting()
    assert "Preview U-FISH priors" in widget.status.text()


def test_optical_controls_map_upstream_values_to_the_correct_cells(viewer, qtbot):
    from napari_localize_psf.widget import LocalizationWidget

    image, _, spacing, _ = gaussian_image()
    viewer.add_image(image, scale=spacing, units="um")
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    expected = optical_parameters(widget.current_config())
    widget._apply_optics()
    qtbot.waitUntil(lambda: not widget._busy, timeout=60000)
    for name, axis in (("sxy", 1), ("sz", 0)):
        row = widget.parameter_names.index(name)
        for column, key in enumerate(
            ("lower_sigma_zyx_um", "upper_sigma_zyx_um", "nominal_sigma_zyx_um")
        ):
            assert float(widget.parameters.item(row, column).text()) == expected[key][axis]
