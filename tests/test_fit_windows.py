"""Fit-window coordinates and real napari display integration."""

import numpy as np
import pytest
from napari.layers import Shapes
from napari.utils.transforms import Affine
from simulator import bead_image

from napari_localize_psf.config import LocalizationConfig, PreviewSettings
from napari_localize_psf.data import fit_window_rectangles, layer_coordinates, prepare_preview
from napari_localize_psf.widget import LocalizationWidget


@pytest.mark.unit
@pytest.mark.parametrize(
    "axes,plane", [("yx", True), ("tzyx", False), ("tyxz", False), ("tczyx", True)]
)
def test_fit_windows_map_pixel_edges_crops_and_preview_indices(axes, plane):
    # Odd pixel windows and clipping come from upstream; the adapter maps their
    # edges into napari's full source axes, including T/C and a selected 2D plane.
    config = LocalizationConfig(
        fit_model="2d" if plane else "3d",
        voxel_size_zyx_um=(0.2, 0.13, 0.21),
        fit_roi_size_um=(1.8, 0.61, 0.91),
        preview=PreviewSettings(
            axes=axes, timepoint=2, channel=1, z_plane=8, crop_zyx_px=(3, 28, 3, 44, 4, 47)
        ),
    )
    points = np.array([[0 if plane else 12.3, 20.2, 21.4], [0, 0.1, 42]])
    rectangles = fit_window_rectangles(points, (1 if plane else 25, 41, 43), config)
    columns = {
        "t": np.full((2, 4), 2),
        "c": np.ones((2, 4)),
        "z": np.full((2, 4), 8) if plane else np.array([[15.3] * 4, [3] * 4]),
        "y": np.array([[20.5, 20.5, 25.5, 25.5], [2.5, 2.5, 5.5, 5.5]]),
        "x": np.array([[22.5, 27.5, 27.5, 22.5], [43.5, 46.5, 46.5, 43.5]]),
    }
    expected = np.stack([columns[axis] for axis in axes], axis=-1)
    np.testing.assert_allclose(rectangles, expected)
    assert fit_window_rectangles(np.empty((0, 3)), (25, 41, 43), config).shape == (0, 4, len(axes))


@pytest.mark.integration
def test_native_fit_windows_follow_source_transforms_roi_and_removal(viewer, qtbot):
    image, parameters, spacing, origin = bead_image()
    source = viewer.add_image(
        np.stack([image, image]),
        axis_labels=tuple("tzyx"),
        scale=(0.03, *np.asarray(spacing) * 1000),
        translate=(0, *np.asarray(origin) * 1000),
        units=("s", "nm", "nm", "nm"),
        affine=Affine(translate=(0.1, 50, -70, 90)),
    )
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    widget.indices["timepoint"].setValue(1)
    widget.geometry.item(1, 0).setText("3")
    widget.geometry.item(2, 0).setText("4")
    config = widget.current_config()
    preview = prepare_preview(source, config)
    # Model centers are inputs to the display adapter, independent of detection.
    points = (parameters[:, [3, 2, 1]] - origin) / spacing - np.array(
        config.preview.crop_zyx_px[::2]
    )
    priors = viewer.add_points(
        layer_coordinates(points, config),
        **{
            name: getattr(source, name)
            for name in ("scale", "translate", "affine", "axis_labels", "units")
        },
    )
    widget.display.add_points(priors)
    active = viewer.layers.selection.active
    rectangles = fit_window_rectangles(points, preview[0].shape, config)
    widget.display.set_fit_windows(priors, rectangles)
    windows = viewer.layers["U-FISH fit windows"]
    assert isinstance(windows, Shapes) and not windows.editable
    assert len(windows.data) == len(points)
    assert viewer.layers.selection.active == active
    assert windows.units == source.units and windows.axis_labels == source.axis_labels
    assert widget.display.roi_layers.findText(windows.name) == -1
    for corners in windows.data:
        for corner in corners:
            np.testing.assert_allclose(windows.data_to_world(corner), source.data_to_world(corner))

    roi = viewer.add_shapes(
        [np.array([[1, 12, 13, 13], [1, 12, 13, 17], [1, 12, 17, 17], [1, 12, 17, 13]])],
        shape_type="rectangle",
        **{
            name: getattr(source, name)
            for name in ("scale", "translate", "affine", "axis_labels", "units")
        },
    )
    widget.display.roi_layers.setCurrentIndex(widget.display.roi_layers.findText(roi.name))
    assert priors.shown.sum() == len(windows.data) == 1
    np.testing.assert_allclose(windows.data[0], rectangles[0])
    roi.data = []
    assert not len(windows.data)
    widget.display.roi_layers.setCurrentIndex(0)
    assert len(windows.data) == len(points)
    viewer.layers.remove(priors)
    assert windows not in viewer.layers


@pytest.mark.integration
def test_fit_windows_are_removed_when_dock_closes(viewer, qtbot):
    image, parameters, spacing, origin = bead_image()
    source = viewer.add_image(image, scale=spacing, translate=origin, units="um")
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    config = widget.current_config()
    points = (parameters[:, [3, 2, 1]] - origin) / spacing
    priors = viewer.add_points(layer_coordinates(points, config))
    widget.display.add_points(priors)
    widget.display.set_fit_windows(priors, fit_window_rectangles(points, image.shape, config))
    widget.close()
    assert "U-FISH fit windows" not in viewer.layers
    assert priors in viewer.layers and source in viewer.layers
