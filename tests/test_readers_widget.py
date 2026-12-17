"""Integration tests of installed readers, npe2 discovery, and the real Qt dock."""

import shlex
import sys

import numpy as np
import pytest
import tifffile
from napari.utils.transforms import Affine
from npe2 import PluginManifest
from qtpy.QtWidgets import QApplication

from napari_localize_psf.config import LocalizationConfig
from napari_localize_psf.data import layer_calibration, open_images, prepare_preview
from napari_localize_psf.widget import LocalizationWidget

pytestmark = pytest.mark.integration


def test_tiff_reader_and_widget_configuration(viewer, qtbot, tmp_path):
    path = tmp_path / "counts.ome.tif"
    image = np.ones((45, 137, 139), dtype=np.uint16)
    tifffile.imwrite(
        path,
        image,
        ome=True,
        metadata={
            "axes": "ZYX",
            "PhysicalSizeZ": 0.2,
            "PhysicalSizeZUnit": "µm",
            "PhysicalSizeY": 0.1,
            "PhysicalSizeYUnit": "µm",
            "PhysicalSizeX": 0.1,
            "PhysicalSizeXUnit": "µm",
        },
        photometric="minisblack",
    )
    layers = open_images(viewer, str(path))
    assert layers[0].source.reader_plugin == "napari-localize-psf"
    spacing, _ = layer_calibration(layers[0], "zyx")
    np.testing.assert_allclose(spacing, (0.2, 0.1, 0.1))
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    for control in (widget.output, widget.results_path, widget.tracking_path):
        assert control.text() == str(tmp_path)
    widget.threshold.setValue(0.6)
    widget.blend.setChecked(False)
    config = widget.current_config()
    assert config.input_uri == str(path)
    assert config.preview.crop_zyx_px == (0, 45, 0, 137, 0, 139)
    assert config.intensity_threshold == 0.6 and not config.blend_3d
    exported = tmp_path / "localization.json"
    config.save(exported)
    widget.apply_config(LocalizationConfig.load(exported))
    assert widget.current_config().model_dump(exclude={"provenance"}) == config.model_dump(
        exclude={"provenance"}
    )
    assert prepare_preview(layers[0], config)[0].shape == image.shape
    assert widget.batch_button.text() == "Copy batch command"


def test_split_file_ome_tiff_positions_share_one_selectable_layer(viewer, qtbot, tmp_path):
    paths = [tmp_path / f"position-{index}.ome.tif" for index in range(2)]
    images = [
        np.full((3, 20, 24), index, dtype=np.uint16)
        for index in range(len(paths))
    ]
    for path, image in zip(paths, images, strict=True):
        tifffile.imwrite(
            path,
            image,
            ome=True,
            photometric="minisblack",
            metadata={"axes": "TYX", "PhysicalSizeY": 0.2, "PhysicalSizeX": 0.1},
        )

    layers = open_images(viewer, [str(path) for path in paths])

    assert len(layers) == 1
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    layer = layers[0]
    assert widget.position_selector.count() == 2
    np.testing.assert_array_equal(layer.data, images[0])
    widget.position_selector.setCurrentIndex(1)
    assert len(layers) == 1
    np.testing.assert_array_equal(layer.data, images[1])
    config = widget.current_config()
    assert config.input_uri == str(paths[1])
    assert config.preview.position == 1

    widget._config_path = tmp_path / "settings.json"
    widget.output.setText(str(tmp_path / "output"))
    widget._copy_batch_command()
    command = widget.command_view.toPlainText()
    assert all(str(path) in command for path in paths)
    assert "position_000" in command and "position_001" in command
    assert "--all-positions" not in command


def test_ome_tiff_r_axis_positions_are_selectable(viewer, qtbot, tmp_path):
    path = tmp_path / "r-axis.ome.tif"
    images = np.stack(
        [np.full((3, 20, 24), index, dtype=np.uint16) for index in range(2)]
    )
    tifffile.imwrite(
        path,
        images,
        ome=True,
        photometric="minisblack",
        metadata={"axes": "RTYX", "PhysicalSizeY": 0.2, "PhysicalSizeX": 0.1},
    )
    with tifffile.TiffFile(path) as stored:
        assert stored.series[0].axes == "RTYX"

    (layer,) = viewer.open(str(path), plugin="napari-localize-psf")
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    assert widget.position_selector.count() == 2
    np.testing.assert_array_equal(layer.data[0], images[0, 0])
    widget.position_selector.setCurrentIndex(1)
    np.testing.assert_array_equal(layer.data[0], images[1, 0])
    assert widget.current_config().preview.position == 1

    widget._config_path = tmp_path / "settings.json"
    widget.output.setText(str(tmp_path / "output"))
    widget._copy_batch_command()
    command = widget.command_view.toPlainText()
    assert str(path) in command and "--all-positions" in command
    assert "position_000" not in command


def test_pyramidal_ome_tiff_reader_preserves_resolution_levels(viewer, tmp_path):
    path = tmp_path / "pyramid.ome.tif"
    fine = np.arange(3 * 30 * 40, dtype=np.uint16).reshape(3, 30, 40)
    coarse = fine[:, ::2, ::2].copy()
    with tifffile.TiffWriter(path, ome=True) as writer:
        writer.write(
            fine,
            subifds=1,
            photometric="minisblack",
            metadata={"axes": "TYX", "PhysicalSizeY": 0.2, "PhysicalSizeX": 0.1},
        )
        writer.write(coarse, subfiletype=1, photometric="minisblack")

    (layer,) = viewer.open(str(path), plugin="napari-localize-psf")
    assert layer.multiscale and tuple(layer.axis_labels) == ("t", "y", "x")
    np.testing.assert_array_equal(layer.data[0], fine)
    np.testing.assert_array_equal(layer.data[1], coarse)
    spacing, _ = layer_calibration(layer, "tyx")
    np.testing.assert_allclose(spacing, (1, 0.2, 0.1))


@pytest.mark.parametrize(
    "store_name,group", [("counts.ome.zarr", "0"), ("counts.ome.zarr", ""), ("counts-store", "")]
)
def test_ome_zarr_reader_multichannel_calibration(viewer, qtbot, tmp_path, store_name, group):
    from yaozarrs import DimSpec, v05
    from yaozarrs.write.v05 import write_bioformats2raw

    path = tmp_path / store_name
    data = np.ones((2, 7, 19, 21), dtype=np.uint16)
    dims = [DimSpec(name="c", size=2)] + [
        DimSpec(name=name, size=size, scale=scale, unit="micrometer")
        for name, size, scale in zip("zyx", data.shape[1:], (0.2, 0.1, 0.1), strict=True)
    ]
    positions = {"0": (-2, 3, -4), "1": (5, -6, 7)}
    images = {}
    ome_xml = tifffile.OmeXml()
    for name, translation in positions.items():
        multiscale = v05.Multiscale.from_dims(dims)
        multiscale.datasets[0].coordinateTransformations.append(
            v05.TranslationTransformation(translation=[0, *translation])
        )
        images[name] = (v05.Image(multiscales=[multiscale]), [data])
        ome_xml.addimage(
            dtype=data.dtype,
            shape=data.shape,
            storedshape=(14, 1, 1, 19, 21, 1),
            axes="CZYX",
        )
    write_bioformats2raw(path, images, ome_xml=str(ome_xml), writer="tensorstore")
    opened = str(path / group)
    selected_group = group or "1"
    layers = open_images(viewer, opened)
    assert len(layers) == (2 if group else 4)
    assert layers[-1].source.reader_plugin == "napari-localize-psf"
    spacing, origin = layer_calibration(layers[-1], "zyx")
    np.testing.assert_allclose(spacing, (0.2, 0.1, 0.1))
    np.testing.assert_allclose(origin, positions[selected_group])
    assert layers[-1].metadata["napari_localize_psf"] == {
        "input_uri": str(path / selected_group),
        "container_uri": opened,
        "source_channel": 1,
        **({"position_number": 1} if not group else {}),
    }
    # The same metadata adapter must also cover images opened through File > Open.
    viewer.layers.clear()
    native = viewer.open(opened, plugin="napari-localize-psf")
    placement = Affine(translate=(10, 20, 30))
    native[-1].affine = placement
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    widget.layers.setCurrentIndex(widget.layers.findData(native[-1]))
    config = widget.current_config()
    np.testing.assert_allclose(
        config.origin_zyx_um, np.asarray(positions[selected_group]) + (10, 20, 30)
    )
    np.testing.assert_allclose(native[-1].scale, (0.2, 0.1, 0.1))
    np.testing.assert_allclose(native[-1].translate, positions[selected_group])
    np.testing.assert_allclose(native[-1].affine.affine_matrix, placement.affine_matrix)
    assert config.input_uri == str(path / selected_group)
    assert config.channel == 1
    for control in (widget.output, widget.results_path, widget.tracking_path):
        assert control.text() == str(tmp_path)
    custom_output = tmp_path / "custom-output"
    custom_results = tmp_path / "results" / "localizations.parquet"
    widget.output.setText(str(custom_output))
    widget.results_path.setText(str(custom_results))
    widget.layers.setCurrentIndex(widget.layers.findData(native[0]))
    widget.layers.setCurrentIndex(widget.layers.findData(native[-1]))
    assert widget.output.text() == str(custom_output)
    assert widget.results_path.text() == widget.tracking_path.text() == str(custom_results)


@pytest.mark.parametrize(
    "positions,store_name",
    [(1, "pyramid.ome.zarr"), (2, "pyramid.ome.zarr"), (1, "pyramid-store")],
)
def test_store_root_opens_highest_resolution_without_xml(
    viewer, qtbot, tmp_path, positions, store_name
):
    from yaozarrs import DimSpec, v05
    from yaozarrs.write.v05 import write_bioformats2raw

    path = tmp_path / store_name
    counts = np.arange(2 * 2 * 7 * 19 * 21, dtype=np.uint16).reshape(2, 2, 7, 19, 21)
    dims = [
        DimSpec(name=axis, size=size, scale=scale, unit="micrometer" if axis in "zyx" else None)
        for axis, size, scale in zip(
            "tczyx", counts.shape, (0.015, 1, 0.23, 0.11, 0.13), strict=True
        )
    ]
    images = {}
    for position in range(positions):
        multiscale = v05.Multiscale.from_dims(dims, n_levels=2)
        for dataset, name in zip(multiscale.datasets, ("fine", "coarse"), strict=True):
            dataset.path = name
            dataset.coordinateTransformations.append(
                v05.TranslationTransformation(translation=[0, 0, -2, 3, -4])
            )
        images[str(position)] = (
            v05.Image(multiscales=[multiscale]),
            [counts + position, counts[:, :, ::2, ::2, ::2] + position],
        )
    write_bioformats2raw(path, images, writer="tensorstore")
    assert not (path / "OME" / "METADATA.ome.xml").exists()
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    widget.path.setText(str(path))  # The user chooses only the store root.
    widget._open()
    assert widget.layers.count() == 2 * positions, widget.status.text()
    widget.layers.setCurrentIndex(widget.layers.count() - 1)
    source = widget.layers.currentData()
    assert source.source.reader_plugin == "napari-localize-psf"
    assert source.multiscale and source.data[0].shape == (2, 7, 19, 21)
    config = widget.current_config()
    assert config.input_uri == str(path / str(positions - 1))
    assert config.preview.crop_zyx_px == (0, 7, 0, 19, 0, 21)
    assert config.channel == 1
    image, origin, _ = prepare_preview(source, config)
    np.testing.assert_array_equal(image, counts[0, 1] + positions - 1)
    np.testing.assert_allclose(config.voxel_size_zyx_um, (0.23, 0.11, 0.13))
    np.testing.assert_allclose(origin, (-2, 3, -4))
    for control in (widget.output, widget.results_path, widget.tracking_path):
        assert control.text() == str(tmp_path)

    settings = tmp_path / "localization.json"
    config.save(settings)
    widget._config_path = settings
    output = tmp_path / "batch results"
    widget.output.setText(str(output))
    widget._copy_batch_command()
    command = widget.command_view.toPlainText()
    batch_input = path
    if sys.platform == "win32":
        quoted_input = "'" + str(batch_input).replace("'", "''") + "'"
        assert f"{quoted_input} '--metadata' " in command
    else:
        assert shlex.split(command)[1:4] == ["-I", "-m", "localize_psf.batch"]
        assert shlex.split(command)[4] == str(batch_input)
    assert command == QApplication.clipboard().text()
    assert ("--all-positions" in command) == (positions > 1)
    assert LocalizationConfig.load(settings).input_uri == config.input_uri
    assert set(tmp_path.iterdir()) == {path, settings}
    assert not output.exists() and not widget._busy


def test_npe2_manifest_instantiates_the_real_widget(viewer, qtbot):
    manifest = PluginManifest.from_distribution("napari-localize-psf")
    assert [reader.command for reader in manifest.contributions.readers] == [
        "napari-localize-psf.ome_zarr",
        "napari-localize-psf.ome_tiff",
    ]
    assert len(manifest.contributions.widgets) == 1
    dock, widget = viewer.window.add_plugin_dock_widget("napari-localize-psf")
    assert isinstance(widget, LocalizationWidget)
    assert dock.widget() is widget
    assert widget._layer is None


def test_uncalibrated_images_require_manual_confirmation(viewer, qtbot):
    viewer.add_image(np.ones((5, 11, 13)))
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    with pytest.raises(ValueError, match="manual calibration"):
        widget.current_config()
    widget.manual.setChecked(True)
    assert widget.current_config().voxel_size_zyx_um == (0.2, 0.1, 0.1)


def test_json_restoration_rejects_a_different_open_dataset(viewer, qtbot):
    viewer.add_image(np.ones((5, 11, 13)), units="um")
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    with pytest.raises(ValueError, match="input image"):
        widget.apply_config(LocalizationConfig(input_uri="different.ome.zarr"))


def test_unsplit_source_channel_matches_preview_and_batch(viewer, qtbot):
    viewer.add_image(np.ones((2, 5, 11, 13)), axis_labels=("c", "z", "y", "x"), units="um")
    widget = LocalizationWidget(viewer)
    qtbot.addWidget(widget)
    widget.indices["channel"].setValue(1)
    widget.batch_all.setChecked(False)
    config = widget.current_config()
    assert config.preview.channel == config.channel == 1
    assert widget.indices["source_channel"].value() == 1
