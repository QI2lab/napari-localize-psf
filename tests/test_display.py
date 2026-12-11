"""Display integration with real napari points, tracks, Shapes and time sliders."""

import numpy as np
import pandas as pd
import pytest
from napari.utils.transforms import Affine

from napari_localize_psf.widget import LocalizationWidget

pytestmark = pytest.mark.integration


def test_track_window_follows_time_and_applies_to_new_results(viewer, qtbot, localizations):
    path, config = localizations
    source = viewer.add_image(
        np.zeros((5, 12, 30, 40), dtype=np.uint8),
        name="counts",
        axis_labels=("t", "z", "y", "x"),
        scale=(0.015, *config.voxel_size_zyx_um),
        translate=(3, *config.origin_zyx_um),
        units=("s", "um", "um", "um"),
    )
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    display = widget.display
    assert "Display" in [widget.tabs.tabText(i) for i in range(widget.tabs.count())]
    assert not display.limit_tracks.isChecked()
    assert not display.track_window.isEnabled()
    display.track_window.setValue(1)
    display.limit_tracks.setChecked(True)
    widget.tracking_path.setText(str(path))
    widget.tracking_frames["last"].setValue(4)
    widget.tracking_min_length.setValue(2)
    for box in widget.tracking_ranges.values():
        box.setValue(0.3)
    widget.run_tracking("preview")
    qtbot.waitUntil(lambda: not widget._busy, timeout=30000)
    overlay = viewer.layers["Tracking preview: counts"]
    original, features = overlay.data.copy(), overlay.features.copy()
    assert overlay.tail_length == overlay.head_length == 1
    viewer.dims.set_point(0, source.data_to_world((2, 0, 0, 0))[0])
    qtbot.waitUntil(lambda: np.isclose(overlay.current_time, 2))
    display.track_window.setValue(2)
    assert overlay.tail_length == overlay.head_length == 2
    display.limit_tracks.setChecked(False)
    assert overlay.tail_length == overlay.head_length == 5
    np.testing.assert_array_equal(overlay.data, original)
    pd.testing.assert_frame_equal(overlay.features, features)
    assert not path.with_name("tracks.parquet").exists()


@pytest.mark.parametrize("kind", ["rectangle", "polygon", "ellipse"])
def test_roi_combines_transforms_time_depth_and_acceptance(viewer, qtbot, kind):
    source = viewer.add_image(np.zeros((4, 10, 10, 10)), axis_labels=("t", "z", "y", "x"))
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    spatial = Affine(rotate=27)
    matrix = np.eye(5)
    matrix[2:4, 2:4] = spatial.linear_matrix
    points = viewer.add_points(
        [[0, 1, 2, 2], [1, 8, 4, 4], [2, 1, 8, 8], [3, 8, 0, 0]],
        axis_labels=source.axis_labels,
        scale=(0.1, 0.2, 2, 3),
        translate=(3, -1, 10, -5),
        affine=Affine(affine_matrix=matrix),
        features={"filter_pass": [True, False, True, True]},
    )
    original = points.data.copy()
    points.shown = [True, False, True, True]
    widget.display.add_points(points)
    roi = viewer.add_shapes(
        [np.array([[1, 1], [1, 5], [5, 5], [5, 1]])],
        shape_type=kind,
        scale=(2, 3),
        translate=(10, -5),
        affine=spatial,
        axis_labels=("y", "x"),
    )
    widget.display.roi_layers.setCurrentIndex(widget.display.roi_layers.findText(roi.name))
    np.testing.assert_array_equal(points.shown, [True, False, False, False])
    widget.display.set_point_mask(points, np.ones(4, dtype=bool))
    np.testing.assert_array_equal(points.shown, [True, True, False, False])
    viewer.dims.set_point(0, 3)
    np.testing.assert_array_equal(points.shown, [True, True, False, False])
    roi.translate = (100, 100)
    assert not points.shown.any()
    widget.display.roi_layers.setCurrentIndex(0)
    assert points.shown.all()
    np.testing.assert_array_equal(points.data, original)
    assert points.features["filter_pass"].tolist() == [True, False, True, True]


def test_roi_splits_tracks_edits_and_restores_complete_rows(viewer, qtbot):
    viewer.add_image(np.zeros((5, 12, 12)), axis_labels=("t", "y", "x"))
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    data = np.array(
        [
            [9, 0, 2, 2],
            [9, 1, 3, 3],
            [9, 2, 8, 8],
            [9, 3, 2, 2],
            [9, 4, 3, 3],
            [10, 0, 9, 9],
            [10, 1, 10, 10],
        ],
        dtype=float,
    )
    features = pd.DataFrame({"particle": data[:, 0].astype(int), "frame": data[:, 1].astype(int)})
    tracks = viewer.add_tracks(data, features=features, axis_labels=("t", "y", "x"))
    features = tracks.features.copy()
    tracks.color_by = "particle"
    widget.display.add_tracks(tracks)
    roi = viewer.add_shapes(
        [np.array([[1, 1], [1, 5], [5, 5], [5, 1]])],
        shape_type="rectangle",
        axis_labels=("y", "x"),
    )
    widget.display.roi_layers.setCurrentIndex(widget.display.roi_layers.findText(roi.name))
    assert tracks.features["frame"].tolist() == [0, 1, 3, 4]
    assert tracks.features["particle"].tolist() == [9, 9, 9, 9]
    assert tracks.data[0, 0] == tracks.data[1, 0]
    assert tracks.data[2, 0] == tracks.data[3, 0] != tracks.data[0, 0]
    assert tracks.color_by == "particle"
    roi.name = "Cell ROI"
    assert widget.display.roi_layers.currentText() == "Cell ROI"
    widget.display.limit_tracks.setChecked(True)
    widget.display.track_window.setValue(1)
    roi.data = []
    assert not tracks.visible
    roi.add(np.array([[1, 1], [1, 5], [5, 5], [5, 1]]), shape_type="polygon")
    assert tracks.visible
    assert tracks.tail_length == tracks.head_length == 1
    roi.data = []
    viewer.layers.remove(roi)
    assert tracks.visible
    np.testing.assert_array_equal(tracks.data, data)
    pd.testing.assert_frame_equal(tracks.features, features)
    assert widget.display.roi_layers.currentData() is None


@pytest.mark.parametrize("axes", ["tzyx", "tyxz", "tyx"])
def test_draw_roi_uses_source_geometry_and_extends_across_time(viewer, qtbot, axes):
    shape = {"t": 4, "z": 10, "y": 10, "x": 10}
    source = viewer.add_image(
        np.zeros(tuple(shape[a] for a in axes)),
        axis_labels=tuple(axes),
        scale=tuple(range(1, len(axes) + 1)),
        translate=tuple(range(10, 10 + len(axes))),
        affine=Affine(translate=np.arange(len(axes)) + 2),
    )
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    display = widget.display
    display.draw_button.click()
    roi = display.roi_layers.currentData()
    assert roi is not None and viewer.layers.selection.active == roi
    assert roi.mode == "add_polygon"
    assert roi.ndim == source.ndim
    np.testing.assert_allclose(
        roi.data_to_world(np.ones(len(axes))), source.data_to_world(np.ones(len(axes)))
    )
    vertices = np.zeros((4, len(axes)))
    vertices[:, axes.index("y")] = [1, 1, 5, 5]
    vertices[:, axes.index("x")] = [1, 5, 5, 1]
    vertices[:, axes.index("t")] = 1
    roi.add(vertices, shape_type="polygon")
    points = np.zeros((3, len(axes)))
    points[:, axes.index("t")] = [0, 2, 3]
    points[:, axes.index("y")] = [2, 4, 8]
    points[:, axes.index("x")] = [2, 4, 8]
    if "z" in axes:
        points[:, axes.index("z")] = [2, 7, 9]
    overlay = widget._replace_points(
        "Batch localizations",
        points,
        {
            name: getattr(source, name)
            for name in ("scale", "translate", "affine", "axis_labels", "units")
        },
        pd.DataFrame(),
    )
    np.testing.assert_array_equal(overlay.shown, [True, True, False])
    widget.shutdown()
    assert overlay.shown.all()
    roi.translate = np.zeros(len(axes))
    viewer.layers.remove(overlay)
    assert not display._points and not display._tracks and not display._shapes


def test_roi_rejects_time_plane_and_drawing_in_3d(viewer, qtbot):
    viewer.add_image(np.zeros((4, 10, 10)), axis_labels=("t", "y", "x"))
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    points = viewer.add_points([[0, 2, 2], [2, 4, 4]], axis_labels=("t", "y", "x"))
    widget.display.add_points(points)
    roi = viewer.add_shapes(
        [np.array([[0, 1, 1], [0, 5, 1], [3, 5, 1], [3, 1, 1]])],
        shape_type="rectangle",
    )
    widget.display.roi_layers.setCurrentIndex(widget.display.roi_layers.findText(roi.name))
    assert "spatial plane" in widget.display.status.text()
    assert not points.shown.any()
    widget.display.roi_layers.setCurrentIndex(0)
    assert points.shown.all()
    viewer.dims.ndisplay = 3
    widget.display.draw_button.click()
    assert "2D view" in widget.display.status.text()
    assert widget.display.roi_layers.currentData() is None


def test_roi_omits_connections_outside_concave_or_disjoint_shapes(viewer, qtbot):
    viewer.add_image(np.zeros((4, 10, 10)), axis_labels=("t", "y", "x"))
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    # Both endpoints are in this U-shaped polygon, across its open center.
    tracks = viewer.add_tracks(
        [[0, 0, 1, 1], [0, 1, 1, 5], [0, 2, 2, 5]],
        features={"particle": [0, 0, 0]},
        axis_labels=("t", "y", "x"),
    )
    widget.display.add_tracks(tracks)
    roi = viewer.add_shapes(
        [np.array([[0, 0], [0, 2], [4, 2], [4, 4], [0, 4], [0, 6], [6, 6], [6, 0]])],
        shape_type="polygon",
    )
    widget.display.roi_layers.setCurrentIndex(widget.display.roi_layers.findText(roi.name))
    assert len(tracks.data) == 3
    assert tracks.data[0, 0] != tracks.data[1, 0] == tracks.data[2, 0]
    roi.data = []
    roi.add(np.array([[0, 0], [0, 2], [3, 2], [3, 0]]), shape_type="rectangle")
    roi.add(np.array([[0, 4], [0, 6], [3, 6], [3, 4]]), shape_type="rectangle")
    assert len(tracks.data) == 3
    assert tracks.data[0, 0] != tracks.data[1, 0] == tracks.data[2, 0]


def test_roi_filters_new_batch_results_with_inferred_image_axes(viewer, qtbot, localizations):
    path, config = localizations
    viewer.add_image(
        np.zeros((5, 12, 60, 40)),
        scale=(1, *config.voxel_size_zyx_um),
        translate=(0, *config.origin_zyx_um),
        units=("s", "um", "um", "um"),
        name="counts",
    )
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    assert widget.axes.text() == "tzyx"
    widget.display.draw_button.click()
    roi = widget.display.roi_layers.currentData()
    roi.add(
        np.array([[0, 0, 6, 12], [0, 0, 6, 18], [0, 0, 12, 18], [0, 0, 12, 12]]),
        shape_type="rectangle",
    )
    widget.results_path.setText(str(path))
    widget.load_batch_results()
    qtbot.waitUntil(lambda: not widget._busy, timeout=10000)
    overlay = viewer.layers["Batch localizations: counts"]
    visible = overlay.features.loc[overlay.shown]
    assert 0 < len(visible) < len(overlay.data)
    assert set(visible["frame"]) == {0, 1, 3, 4}
    assert set(visible["channel"]) == {0}
    np.testing.assert_allclose(visible["yum"], 4)
    widget.display.roi_layers.setCurrentIndex(0)
    assert overlay.shown.all()
