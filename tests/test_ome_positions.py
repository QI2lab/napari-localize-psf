"""Preview and track independent positions in real synthetic OME files."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import tifffile
from localize_psf.localization_io import ome_image_positions, open_image, position_output_dir

from napari_localize_psf.data import prepare_preview
from napari_localize_psf.widget import LocalizationWidget

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("layout", ["tiff-series", "tiff-position-axis", "zarr-bioformats2raw"])
def test_ome_positions_preview_and_track_independently(
    viewer, qtbot, tmp_path, localizations, layout
):
    planar = layout == "tiff-position-axis"
    axes = "tyx" if planar else "tzyx"
    shape = (5, 30, 40) if planar else (5, 7, 30, 40)
    counts = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    counts = np.stack((counts, counts + 10000))
    origin = [(0.0 if planar else -2, 3, -4), (0.0 if planar else -1, 3.5, -3.5)]
    spacing = (0.23, 0.115, 0.15)
    path = tmp_path / "positions.ome.tif"
    tiff_calibration = dict(
        PhysicalSizeZ=spacing[0],
        PhysicalSizeY=spacing[1],
        PhysicalSizeX=spacing[2],
        TimeIncrement=0.02,
    )
    if planar:
        tifffile.imwrite(
            path,
            counts,
            ome=True,
            photometric="minisblack",
            metadata=dict(
                tiff_calibration,
                axes="PTYX",
                TypeDescription={"P": "position"},
                Plane=dict(
                    PositionY=np.repeat([p[1] for p in origin], shape[0]).tolist(),
                    PositionX=np.repeat([p[2] for p in origin], shape[0]).tolist(),
                ),
            ),
        )
    elif layout == "tiff-series":
        with tifffile.TiffWriter(path, ome=True) as writer:
            for position, data in zip(origin, counts, strict=True):
                z, y, x = position
                planes = dict(
                    PositionZ=np.tile(z + np.arange(shape[1]) * spacing[0], shape[0]).tolist(),
                    PositionY=[y] * (shape[0] * shape[1]),
                    PositionX=[x] * (shape[0] * shape[1]),
                )
                writer.write(
                    data,
                    photometric="minisblack",
                    metadata=dict(tiff_calibration, axes="TZYX", Plane=planes),
                )
    else:
        from yaozarrs import DimSpec, v05
        from yaozarrs.write.v05 import write_bioformats2raw

        path = tmp_path / "positions.ome.zarr"
        dims = [
            DimSpec(
                name=axis, size=size, scale=scale, unit="second" if axis == "t" else "micrometer"
            )
            for axis, size, scale in zip(axes, shape, (0.02, *spacing), strict=True)
        ]
        images = {}
        for index, (position, data) in enumerate(zip(origin, counts, strict=True)):
            pyramid = v05.Multiscale.from_dims(dims)
            pyramid.datasets[0].coordinateTransformations.append(
                v05.TranslationTransformation(translation=[0, *position])
            )
            images[str(index)] = (v05.Image(multiscales=[pyramid]), [data])
        write_bioformats2raw(path, images, writer="tensorstore")

    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    widget.path.setText(str(path))
    widget._open()
    assert widget.layers.count() == 2, widget.status.text()
    root = tmp_path / "batch"
    result_file = pq.read_table(localizations[0])
    for index, source in enumerate(ome_image_positions(str(path))):
        widget.layers.setCurrentIndex(index)
        layer = widget.layers.currentData()
        assert layer.visible
        assert not widget.layers.itemData(1 - index).visible
        widget.indices["timepoint"].setValue(1)
        settings = widget.current_config()
        assert settings.preview.axes == axes and settings.preview.position == index
        assert settings.fit_model == ("2d" if planar else "3d")
        preview, preview_origin, _ = prepare_preview(layer, settings)
        np.testing.assert_array_equal(preview[0] if planar else preview, counts[index, 1])
        np.testing.assert_allclose(preview_origin, origin[index])
        data, info = open_image(source.uri, series=source.series, position=source.position)
        np.testing.assert_array_equal(np.asarray(data[1]), counts[index, 1])
        np.testing.assert_allclose(info["origin_zyx_um"], origin[index])
        output = position_output_dir(root, index)
        output.mkdir(parents=True)
        metadata = settings.model_dump(mode="json")
        metadata.update(series=source.series, position=source.position)
        metadata["input_uri"] = str(
            tmp_path / "previous-mount" / Path(source.uri).relative_to(tmp_path)
        )
        table = result_file.replace_schema_metadata(
            {b"localize_psf": json.dumps({"metadata": metadata}).encode()}
        )
        pq.write_table(table, output / "localizations.parquet")

    legacy = tmp_path / "legacy-batch" / "localizations.parquet"
    legacy.parent.mkdir()
    pq.write_table(table, legacy)
    widget.results_path.setText(str(legacy))
    widget.results_button.click()
    qtbot.waitUntil(lambda: not widget._busy, timeout=15000)
    selected_layer = widget.layers.currentData()
    overlay = viewer.layers[f"Batch localizations: {selected_layer.name}"]
    assert overlay.metadata["batch_results_path"] == str(legacy)

    settings_file = tmp_path / "settings.json"
    widget._config_path = settings_file
    widget.output.setText(str(root))
    widget._copy_batch_command()
    command = widget.command_view.toPlainText()
    assert str(path) in command and "--all-positions" in command
    assert json.loads(settings_file.read_text())["preview"]["position"] == 1
    widget.tracking_min_length.setValue(2)
    widget.tracking_drift_correction.setChecked(True)
    widget.tracking_preview_button.click()
    qtbot.waitUntil(lambda: not widget._busy, timeout=15000)
    selected_layer = widget.layers.currentData()
    preview = viewer.layers[f"Tracking preview: {selected_layer.name}"]
    assert preview.metadata["configuration"]["tracking"]["drift_subtracted"]
    assert preview.metadata["batch_results_path"] == str(
        position_output_dir(root, 1) / "localizations.parquet"
    )
    assert not list(root.glob("*/tracks.parquet"))
    widget.tracking_run_button.click()
    qtbot.waitUntil(lambda: not widget._busy, timeout=30000)
    assert "2 position folders" in widget.tracking_status.text()
    for index in range(2):
        output = position_output_dir(root, index)
        raw = pq.read_table(output / "tracks.parquet").to_pandas()
        tracks = pq.read_table(output / "drift_corrected_tracks.parquet").to_pandas()
        np.testing.assert_allclose(tracks["xum"], -2.0)
        np.testing.assert_allclose(raw["xum"], -2.0 + 0.1 * raw["frame"])
        settings = json.loads((output / "tracking.json").read_text())["tracking"]
        assert settings["drift"]["analysis"]["drift_subtracted"]
    assert [layer.name for layer in viewer.layers if layer.name.startswith("Tracks:")] == [
        f"Tracks: {selected_layer.name}"
    ]
    widget.layers.setCurrentIndex(0)
    selected_layer = widget.layers.currentData()
    widget.tracking_load_button.click()
    qtbot.waitUntil(lambda: not widget._busy, timeout=15000)
    saved = viewer.layers[f"Tracks: {selected_layer.name}"]
    assert saved.metadata["batch_results_path"] == str(
        position_output_dir(root, 0) / "localizations.parquet"
    )
