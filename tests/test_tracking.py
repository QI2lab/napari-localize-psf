"""Real Trackpy integration with simulated localization coordinates and Parquet IO."""

import json
import re
from concurrent.futures import CancelledError
from threading import Event

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import trackpy as tp
from pypdf import PdfReader
from tracking_truth import particle_memberships

from napari_localize_psf.tracking import analyze_tracks, link_localizations, write_analysis_pdf

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("memory, expected_tracks", [(0, 4), (1, 3)])
def test_real_linking_preserves_units_gaps_channels_and_candidate_ids(
    localizations, localization_memberships, memory, expected_tracks
):
    path, _ = localizations
    before = path.read_bytes()
    tracks, metadata = link_localizations(
        path, search_range_um=(0.3, 0.3, 0.3), memory=memory, min_length=2
    )
    assert len(tracks) == 14
    assert tracks["particle"].nunique() == expected_tracks
    assert particle_memberships(tracks) == localization_memberships[memory]
    assert tracks.groupby("particle")["channel"].nunique().eq(1).all()
    assert set(tracks["candidate_id"]) == set(range(14))
    assert metadata["tracking"]["skipped_nonfinite"] == 1
    np.testing.assert_allclose(tracks["xum"], -2 + 0.1 * tracks["frame"])
    np.testing.assert_allclose(tracks["x"], (tracks["xum"] + 4) / 0.15)
    assert path.read_bytes() == before
    assert not path.with_name("tracks.parquet").exists()


@pytest.mark.parametrize("localizations", ["2d", "3d"], indirect=True)
def test_trackpy_removes_known_drift_in_each_channel(localizations, localization_memberships):
    path, config = localizations
    table = pq.read_table(path)
    frame = table["candidate_timepoints"].to_numpy()
    channel = table["candidate_channels"].to_numpy()
    offsets = (frame * np.where(channel == 0, 1, -1))[:, None] * [0.1, 0.04, 0.03]
    fits = np.array(table["fit_params"].to_pylist())
    fits[:, 1] = -2
    fits[:, 1:4] += offsets
    table = table.set_column(
        table.schema.get_field_index("fit_params"), "fit_params", pa.array(fits.tolist())
    )
    pq.write_table(table, path)

    settings = dict(search_range_um=(0.3, 0.3, 0.3), memory=1, min_length=2)
    raw, metadata = link_localizations(path, **settings)
    assert metadata["tracking"]["drift_correction"] is False
    tracks, metadata = link_localizations(path, **settings, drift_correction=True, save=True)
    assert particle_memberships(tracks) == localization_memberships[1]
    assert metadata["tracking"]["drift_correction"] is True
    analysis = metadata["tracking"]["analysis"]
    assert analysis["drift_subtracted"] is False
    saved_drift = metadata["tracking"]["drift"]
    assert saved_drift["analysis"]["drift_subtracted"] is True
    assert saved_drift["smoothing"] == 0
    assert saved_drift["position_unit"] == "micrometer"
    pd.testing.assert_frame_equal(pd.read_parquet(path.with_name("tracks.parquet")), raw)
    pd.testing.assert_frame_equal(
        pd.read_parquet(path.with_name(saved_drift["tracks_file"])), tracks
    )
    for index, axis in enumerate("zyx"):
        physical = f"{axis}um"
        np.testing.assert_array_equal(tracks[f"{axis}_raw"], raw[axis])
        np.testing.assert_array_equal(tracks[f"{physical}_raw"], raw[physical])
        if axis == "z" and config.fit_model == "2d":
            np.testing.assert_array_equal(tracks[physical], raw[physical])
            np.testing.assert_array_equal(tracks[axis], raw[axis])
            continue
        initial = raw.groupby("particle")[physical].transform("first")
        np.testing.assert_allclose(tracks[physical], initial, atol=1e-12)
        np.testing.assert_allclose(
            tracks[axis], (initial - config.origin_zyx_um[index]) / config.voxel_size_zyx_um[index]
        )
    drift = pd.read_parquet(path.with_name(saved_drift["file"]))
    columns = saved_drift["position_columns"]
    for channel_id, offsets in drift.groupby("channel"):
        offsets = offsets.set_index("frame")[columns]
        expected = offsets.index.to_numpy()[:, None] * (1 if channel_id == 0 else -1)
        np.testing.assert_array_equal(offsets.index, [1, 2, 3, 4])
        np.testing.assert_allclose(offsets["xum"], expected[:, 0] * 0.1)
        rows = raw.loc[raw["channel"] == channel_id].astype(dict.fromkeys(columns, "float64"))
        replayed = tp.subtract_drift(rows, offsets)
        corrected = tracks.loc[tracks["channel"] == channel_id].set_index(["frame", "particle"])
        pd.testing.assert_frame_equal(
            replayed[columns].sort_index(), corrected[columns].sort_index()
        )

    raw_steps = pd.read_parquet(path.with_name("step_sizes.parquet"))
    np.testing.assert_allclose(raw_steps["dx_um"].abs(), 0.1)
    steps = pd.read_parquet(path.with_name("drift_corrected_step_sizes.parquet"))
    step_columns = ["dy_um", "dx_um"] if config.fit_model == "2d" else ["dz_um", "dy_um", "dx_um"]
    np.testing.assert_allclose(steps[step_columns], 0, atol=1e-12)
    for result in (analysis, saved_drift["analysis"]):
        assert all(path.with_name(name).is_file() for name in result["files"])
        report = PdfReader(path.with_name(result["report_file"]))
        assert len(report.pages) == 2 * result["report_pages_per_channel"]
        titles = [page.extract_text() for page in report.pages]
        assert any("Step-size distribution: z" in title for title in titles) == (
            config.fit_model == "3d"
        )
    diagnostics = PdfReader(path.with_name(saved_drift["diagnostics_file"]))
    assert len(diagnostics.pages) == 2
    for channel_id, page in enumerate(diagnostics.pages):
        text = page.extract_text()
        assert f"Channel {channel_id}" in text
        assert "Raw position cloud" in text
        assert "Drift-corrected position cloud" in text
        assert "Estimated ensemble drift" in text

    one_frame, metadata = link_localizations(
        path, first_frame=1, last_frame=1, min_length=1, drift_correction=True, save=True
    )
    assert metadata["tracking"]["drift_subtracted"] is False
    np.testing.assert_array_equal(one_frame["xum"], one_frame["xum_raw"])
    assert pd.read_parquet(path.with_name(saved_drift["file"])).empty
    empty_diagnostics = PdfReader(path.with_name(saved_drift["diagnostics_file"]))
    assert "No drift estimate" in empty_diagnostics.pages[0].extract_text()

    _, metadata = link_localizations(path, **settings, save=True)
    assert "drift" not in metadata["tracking"]
    assert not path.with_name(saved_drift["file"]).exists()
    assert not path.with_name(saved_drift["tracks_file"]).exists()
    pd.testing.assert_frame_equal(pd.read_parquet(path.with_name("tracks.parquet")), raw)


@pytest.mark.parametrize("localizations", ["2d", "3d"], indirect=True)
def test_adaptive_parameters_link_a_crowded_localization_table(localizations):
    from trackpy import SubnetOversizeException

    path, config = localizations
    metadata = pq.read_schema(path).metadata
    # Simulated contracting-grid coordinates from Trackpy's adaptive-search
    # tutorial challenge the real linker through the plugin's Parquet adapter.
    y, x = np.mgrid[-10:11, -10:11].reshape(2, -1)
    count = len(x)
    parameters = np.tile([100.0, 0, 0, 0, 0.15, 0.3, 5], (2 * count, 1))
    parameters[:, 1] = np.concatenate((x, 0.95 * x))
    parameters[:, 2] = np.concatenate((y, 0.95 * y))
    table = pa.table(
        {
            "fit_params": parameters.tolist(),
            "success": np.ones(2 * count, dtype=bool),
            "candidate_ids": np.arange(2 * count),
            "candidate_timepoints": np.repeat([0, 1], count),
            "candidate_channels": np.zeros(2 * count, dtype=int),
        }
    ).replace_schema_metadata(metadata)
    pq.write_table(table, path)
    ranges = (0.2 if config.fit_model == "2d" else 1.9, 0.95, 0.95)
    with pytest.raises(SubnetOversizeException):
        link_localizations(path, search_range_um=ranges, min_length=2)
    fine, settings = link_localizations(
        path,
        search_range_um=ranges,
        min_length=2,
        adaptive_stop_um=0.56,
        adaptive_step=0.99,
    )
    assert len(fine) == 2 * count
    assert fine.groupby("particle")["frame"].nunique().eq(2).all()
    assert settings["tracking"]["adaptive_stop_um"] == 0.56
    assert settings["tracking"]["adaptive_step"] == 0.99
    coarse, _ = link_localizations(
        path,
        search_range_um=ranges,
        min_length=2,
        adaptive_stop_um=0.56,
        adaptive_step=0.5,
    )
    assert len(coarse) < len(fine)
    assert not path.with_name("tracking.json").exists()


@pytest.mark.parametrize(
    "localizations, frame_interval_s, step_components",
    [("3d", None, "rzyx"), ("3d", 0.02, "rzyx"), ("2d", 0.02, "ryx")],
    indirect=["localizations"],
)
def test_frame_selection_minimum_length_empty_and_saved_results(
    localizations, frame_interval_s, step_components
):
    path, config = localizations
    preview, metadata = link_localizations(
        path,
        search_range_um=(0.3, 0.3, 0.3),
        memory=1,
        min_length=3,
        first_frame=1,
        last_frame=3,
    )
    assert set(preview["frame"]) == {1, 2, 3}
    assert len(preview) == 6 and preview["particle"].nunique() == 2
    assert metadata["tracking"]["first_frame"] == 1
    assert metadata["tracking"]["last_frame"] == 3
    assert not path.with_name("tracking.json").exists()
    assert not path.with_name("tracking_analysis.pdf").exists()
    tracks, metadata = link_localizations(
        path,
        search_range_um=(0.3, 0.3, 0.3),
        memory=1,
        channel=1,
        min_length=2,
        save=True,
        frame_interval_s=frame_interval_s,
    )
    pd.testing.assert_frame_equal(pd.read_parquet(path.with_name("tracks.parquet")), tracks)
    assert json.loads(path.with_name("tracking.json").read_text()) == metadata
    assert metadata["origin_zyx_um"] == list(config.origin_zyx_um)
    assert metadata["tracking"]["first_frame"] is None
    assert metadata["tracking"]["channel"] == 1
    assert metadata["tracking"]["frame_interval_s"] == frame_interval_s
    assert metadata["tracking"]["dimensions"] == config.fit_model
    analysis = metadata["tracking"]["analysis"]
    assert len(analysis["files"]) == 4
    reader = PdfReader(path.with_name(analysis["report_file"]))
    assert len(reader.pages) == analysis["report_pages_per_channel"] == len(step_components) + 2
    page_index = 0
    for kind in ("Step-size distribution", "Ensemble MSD", "Individual MSDs"):
        for component in step_components if kind == "Step-size distribution" else "r":
            title = (
                f"{kind}: {component} (channel 1)"
                if kind == "Step-size distribution"
                else f"{kind} (channel 1)"
            )
            text = reader.pages[page_index].extract_text()
            assert text.count(title) == 1
            if kind == "Step-size distribution":
                xlabel = f"{'r' if component == 'r' else 'Δ' + component} (µm)"
                ylabel = "Probability per bin"
            else:
                xlabel = "Lag (frames)" if frame_interval_s is None else "Lag time (s)"
                ylabel = "MSD (µm²)"
            for label in (title, xlabel, ylabel):
                assert label in text
                text = text.replace(label, "")
            assert re.fullmatch(r"[\s0-9eE+.−-]*", text)
            page_index += 1
    for name in analysis["files"]:
        schema = pq.read_schema(path.with_name(name))
        assert json.loads(schema.metadata[b"napari_localize_psf_tracking"]) == metadata
    steps = pd.read_parquet(path.with_name("step_sizes.parquet"))
    np.testing.assert_array_equal(steps["frame_start"], np.arange(4))
    np.testing.assert_allclose(steps["dx_um"], 0.1)
    np.testing.assert_allclose(steps["r_um"], 0.1)
    individual = pd.read_parquet(path.with_name("msd_individual.parquet"))
    ensemble = pd.read_parquet(path.with_name("msd_ensemble.parquet"))
    for table in (individual, ensemble):
        np.testing.assert_allclose(table["msd_r_um2"], 0.01 * table["lag_frames"] ** 2, atol=1e-12)
        if frame_interval_s is None:
            assert table["lag_time_s"].isna().all()
        else:
            np.testing.assert_allclose(table["lag_time_s"], table["lag_frames"] * frame_interval_s)
    distributions = pd.read_parquet(path.with_name("step_size_distributions.parquet"))
    assert set(distributions["component"]) == {"r", "z", "y", "x"}
    assert distributions.groupby("component")["count"].sum().eq(4).all()
    np.testing.assert_allclose(distributions.groupby("component")["probability"].sum(), 1)
    empty, _ = link_localizations(
        path, search_range_um=(0.3, 0.3, 0.3), first_frame=10, last_frame=12
    )
    assert empty.empty and empty["particle"].dtype == np.int64


def test_analysis_keeps_channels_signed_components_gaps_and_all_frame_lags(localizations):
    path, _ = localizations
    tracks, _ = link_localizations(path, search_range_um=(0.3, 0.3, 0.3), memory=1, min_length=2)
    outputs = analyze_tracks(tracks, frame_interval_s=0.015)
    steps = outputs["step_sizes.parquet"]
    assert len(steps) == 10
    assert set(steps["channel"]) == {0, 1}
    assert steps["frame_end"].sub(steps["frame_start"]).eq(1).all()
    gapped = tracks.loc[(tracks["channel"] == 0) & tracks["yum"].eq(4), "particle"].iloc[0]
    assert steps.loc[steps["particle"] == gapped, "frame_start"].tolist() == [0, 3]
    frames = np.arange(105)
    # Simulate GPU-fit coordinates with float32 storage and a large physical origin.
    velocity = np.array([0.125, -0.0625, 0.03125])
    origin = np.array([6.25, 15.5, 135.5])
    motion = pd.DataFrame(
        {
            "particle": 7,
            "channel": 0,
            "frame": frames,
            **{
                f"{axis}um": (origin[index] + velocity[index] * frames).astype(np.float32)
                for index, axis in enumerate("zyx")
            },
        }
    )
    opposite = motion.assign(
        channel=1,
        **{
            f"{axis}um": (origin[index] - velocity[index] * frames).astype(np.float32)
            for index, axis in enumerate("zyx")
        },
    )
    outputs = analyze_tracks(
        pd.concat([motion, opposite], ignore_index=True), frame_interval_s=0.02
    )
    samples = outputs["step_sizes.parquet"]
    histograms = outputs["step_size_distributions.parquet"]
    shared = histograms.loc[(histograms["channel"] == 0) & (histograms["component"] == "r")]
    for _, histogram in histograms.groupby(["channel", "component"]):
        np.testing.assert_array_equal(histogram["bin_left_um"], shared["bin_left_um"])
        np.testing.assert_array_equal(histogram["bin_right_um"], shared["bin_right_um"])
    report = path.with_name("shared-limits.pdf")
    write_analysis_pdf(outputs, report, frame_interval_s=0.02)
    reader = PdfReader(report)
    assert len(reader.pages) == 12
    reference_ticks = None
    for page_index in [*range(4), *range(6, 10)]:
        text = reader.pages[page_index].extract_text().rsplit("\n", 1)[0]
        ticks = re.findall(r"[−-]?\d+(?:\.\d+)?(?:e[−+-]?\d+)?", text)
        assert ticks
        if reference_ticks is None:
            reference_ticks = ticks
        assert ticks == reference_ticks
    for channel, sign in ((0, 1), (1, -1)):
        selected = samples.loc[samples["channel"] == channel]
        np.testing.assert_allclose(
            selected[["dz_um", "dy_um", "dx_um"]],
            np.tile(sign * velocity, (104, 1)),
        )
        np.testing.assert_allclose(selected["r_um"], np.linalg.norm(velocity))
    for name in ("msd_individual.parquet", "msd_ensemble.parquet"):
        table = outputs[name]
        assert table.groupby("channel")["lag_frames"].max().eq(104).all()
        np.testing.assert_allclose(
            table["msd_r_um2"], np.sum(velocity**2) * table["lag_frames"] ** 2, atol=1e-8
        )
        for axis, speed in zip("zyx", velocity, strict=True):
            np.testing.assert_allclose(
                table[f"msd_{axis}_um2"], speed**2 * table["lag_frames"] ** 2, atol=1e-8
            )
        np.testing.assert_allclose(table["lag_time_s"], 0.02 * table["lag_frames"])


@pytest.mark.parametrize(
    "cancel_stage",
    ["Analyzing", "Saving msd_individual.parquet", "Writing PDF: Step-size distribution: z"],
)
def test_empty_analysis_and_cancelled_analysis_preserve_saved_files(localizations, cancel_stage):
    path, _ = localizations
    tracks, metadata = link_localizations(
        path, search_range_um=(0.3, 0.3, 0.3), memory=1, min_length=2, save=True
    )
    filenames = [
        "tracks.parquet",
        "tracking.json",
        metadata["tracking"]["analysis"]["report_file"],
        *metadata["tracking"]["analysis"]["files"],
    ]
    before = {name: path.with_name(name).read_bytes() for name in filenames}
    cancelled = Event()

    def cancel_analysis(message):
        if message.startswith(cancel_stage):
            cancelled.set()

    with pytest.raises(CancelledError):
        link_localizations(
            path,
            search_range_um=(0.3, 0.3, 0.3),
            memory=1,
            min_length=2,
            save=True,
            cancelled=cancelled,
            progress=cancel_analysis,
        )
    assert {name: path.with_name(name).read_bytes() for name in filenames} == before
    assert not list(path.parent.glob(".tracking-*"))
    singleton = analyze_tracks(tracks.iloc[:1])
    assert all(table.empty for table in singleton.values())
    empty, metadata = link_localizations(
        path, search_range_um=(0.3, 0.3, 0.3), min_length=100, save=True
    )
    assert empty.empty
    for name in metadata["tracking"]["analysis"]["files"]:
        table = pd.read_parquet(path.with_name(name))
        assert table.empty and len(table.columns) > 0
    assert len(PdfReader(path.with_name("tracking_analysis.pdf")).pages) == 6


@pytest.mark.parametrize(
    "localizations, expected_tracks", [("2d", 1), ("3d", 0)], indirect=["localizations"]
)
def test_saved_fit_model_selects_physical_positions(localizations, expected_tracks):
    path, _ = localizations
    table = pq.read_table(path).slice(0, 2)
    parameters = np.asarray(table["fit_params"].to_pylist())
    parameters[1, 3] += 1
    table = table.set_column(
        table.schema.get_field_index("fit_params"), "fit_params", pa.array(parameters.tolist())
    )
    pq.write_table(table, path)
    tracks, _ = link_localizations(path, search_range_um=(0.2, 0.3, 0.3), min_length=2)
    assert tracks["particle"].nunique() == expected_tracks


def test_cancellation_and_invalid_settings_do_not_write_results(localizations):
    path, _ = localizations
    cancelled = Event()

    def cancel_on_progress(message):
        cancelled.set()

    with pytest.raises(CancelledError):
        link_localizations(
            path,
            search_range_um=(0.3, 0.3, 0.3),
            save=True,
            cancelled=cancelled,
            progress=cancel_on_progress,
        )
    assert not path.with_name("tracks.parquet").exists()
    assert not path.with_name("tracking.json").exists()
    for settings in (
        {"first_frame": 4, "last_frame": 1},
        {"memory": -1},
        {"min_length": 0},
        {"adaptive_stop_um": 0.4},
        {"adaptive_stop_um": 0.3},
        {"adaptive_stop_um": 0},
        {"adaptive_stop_um": float("nan")},
        {"adaptive_step": 0},
        {"adaptive_step": 1},
        {"adaptive_step": -0.1},
        {"adaptive_step": float("nan")},
        {"adaptive_step": float("inf")},
        {"channel": -1},
        {"frame_interval_s": 0},
        {"frame_interval_s": float("nan")},
        {"input_uri": str(path.parent / "other.ome.zarr")},
    ):
        with pytest.raises(ValueError):
            link_localizations(path, search_range_um=(0.3, 0.3, 0.3), **settings)
