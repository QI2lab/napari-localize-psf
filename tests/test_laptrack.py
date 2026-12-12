"""Real LapTrack serial/Joblib linking through the plugin's localization adapter."""

import json
import sys
from concurrent.futures import CancelledError
from threading import Event

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pypdf import PdfReader
from tracking_truth import particle_memberships

from napari_localize_psf.tracking import analyze_tracks, link_localizations

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.version_info >= (3, 15), reason="LapTrack supports Python below 3.15"),
]


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("missing_frames, expected_tracks", [(0, 4), (1, 3)])
@pytest.mark.parametrize("dimensions", ["2d", "3d"])
def test_laptrack_normalizes_serial_and_parallel_tracks(
    localizations, localization_memberships, workers, missing_frames, expected_tracks, dimensions
):
    path, _ = localizations
    before = path.read_bytes()
    tracks, metadata = link_localizations(
        path,
        tracker="laptrack",
        max_distance_um=0.3,
        gap_closing_missing_frames=missing_frames,
        workers=workers,
        dimensions=dimensions,
        min_length=2,
        # Inactive Trackpy options must not affect LapTrack validation/linking.
        search_range_um=(0, 0, 0),
        adaptive_stop_um=-1,
        adaptive_step=0,
        memory=-1,
    )
    assert len(tracks) == 14
    assert tracks["particle"].dtype == np.int64
    assert tracks["particle"].nunique() == expected_tracks
    assert particle_memberships(tracks) == localization_memberships[missing_frames]
    assert tracks.groupby("particle")["channel"].nunique().eq(1).all()
    assert not tracks.duplicated(["particle", "frame"]).any()
    assert set(tracks["candidate_id"]) == set(range(14))
    np.testing.assert_allclose(tracks["xum"], -2 + 0.1 * tracks["frame"])
    np.testing.assert_allclose(tracks["x"], (tracks["xum"] + 4) / 0.15)
    reference, _ = link_localizations(
        path,
        search_range_um=(0.3, 0.3, 0.3),
        memory=missing_frames,
        dimensions=dimensions,
        min_length=2,
    )
    assert tracks.columns.tolist() == reference.columns.tolist()
    assert particle_memberships(reference) == localization_memberships[missing_frames]
    pd.testing.assert_frame_equal(
        tracks.drop(columns="particle").sort_values("candidate_id").reset_index(drop=True),
        reference.drop(columns="particle").sort_values("candidate_id").reset_index(drop=True),
    )
    settings = metadata["tracking"]
    assert settings["schema_version"] == 2
    assert settings["tracker"] == "laptrack" and settings["tracker_version"]
    assert settings["package_versions"]["laptrack_commit"]
    assert settings["package_versions"]["joblib"]
    assert settings["skipped_nonfinite"] == 1
    assert settings["workers"] == workers
    parameters = settings["laptrack_parameters"]
    assert parameters["parallel_backend"] == ("serial" if workers == 1 else "joblib")
    assert parameters["n_jobs"] == workers
    assert parameters["cutoff"] == pytest.approx(0.09)
    assert parameters["gap_closing_cutoff"] == (0.3**2 if missing_frames else False)
    assert parameters["gap_closing_max_frame_count"] == missing_frames + 1
    assert parameters["splitting_cutoff"] is False
    assert parameters["merging_cutoff"] is False
    assert parameters["metric"] == parameters["gap_closing_metric"] == "sqeuclidean"
    assert path.read_bytes() == before
    assert not path.with_name("tracks.parquet").exists()


def test_laptrack_preview_saved_analysis_and_empty_results(localizations):
    path, _ = localizations
    preview, settings = link_localizations(
        path,
        tracker="laptrack",
        max_distance_um=0.3,
        min_length=3,
        channel=1,
        first_frame=1,
        last_frame=3,
        workers=2,
    )
    assert set(preview["frame"]) == {1, 2, 3}
    assert set(preview["channel"]) == {1}
    assert settings["tracking"]["first_frame"] == 1
    assert not path.with_name("tracking.json").exists()
    tracks, metadata = link_localizations(
        path,
        tracker="laptrack",
        max_distance_um=0.3,
        min_length=2,
        workers=2,
        save=True,
        frame_interval_s=0.02,
    )
    assert json.loads(path.with_name("tracking.json").read_text()) == metadata
    pd.testing.assert_frame_equal(pd.read_parquet(path.with_name("tracks.parquet")), tracks)
    analyses = analyze_tracks(tracks, frame_interval_s=0.02)
    assert metadata["tracking"]["analysis"]["files"] == list(analyses)
    for name, expected in analyses.items():
        pd.testing.assert_frame_equal(pd.read_parquet(path.with_name(name)), expected)
    for name in ("tracks.parquet", *analyses):
        encoded = pq.read_schema(path.with_name(name)).metadata[b"napari_localize_psf_tracking"]
        assert json.loads(encoded) == metadata
    assert len(PdfReader(path.with_name("tracking_analysis.pdf")).pages) == 12
    saved = path.with_name("tracks.parquet").read_bytes()
    for selection in ({"first_frame": 10, "last_frame": 12}, {"min_length": 100}):
        empty, _ = link_localizations(path, tracker="laptrack", **selection)
        assert empty.empty and empty["particle"].dtype == np.int64
        assert empty.columns.tolist() == tracks.columns.tolist()
    assert path.with_name("tracks.parquet").read_bytes() == saved


@pytest.mark.parametrize("dimensions, expected_tracks", [("2d", 1), ("3d", 0)])
def test_laptrack_selects_physical_xy_or_zyx(localizations, dimensions, expected_tracks):
    path, _ = localizations
    table = pq.read_table(path).slice(0, 2)
    parameters = np.asarray(table["fit_params"].to_pylist())
    parameters[1, 3] += 1
    table = table.set_column(
        table.schema.get_field_index("fit_params"), "fit_params", pa.array(parameters.tolist())
    )
    pq.write_table(table, path)
    tracks, _ = link_localizations(
        path, tracker="laptrack", max_distance_um=0.3, dimensions=dimensions, min_length=2
    )
    assert tracks["particle"].nunique() == expected_tracks


@pytest.mark.parametrize("workers", [1, 2])
def test_laptrack_cancelled_runs_do_not_save(localizations, workers):
    path, _ = localizations
    cancelled = Event()

    def cancel_on_progress(message):
        cancelled.set()

    with pytest.raises(CancelledError):
        link_localizations(
            path,
            tracker="laptrack",
            workers=workers,
            min_length=2,
            save=True,
            cancelled=cancelled,
            progress=cancel_on_progress,
        )
    assert not path.with_name("tracks.parquet").exists()
    assert not path.with_name("tracking.json").exists()


@pytest.mark.parametrize(
    "settings",
    [
        {"workers": 0},
        {"workers": -1},
        {"workers": 1.5},
        {"workers": True},
        {"max_distance_um": 0},
        {"max_distance_um": float("nan")},
        {"max_distance_um": float("inf")},
        {"gap_closing_missing_frames": -1},
        {"gap_closing_missing_frames": 1.5},
        {"gap_closing_missing_frames": True},
        {"tracker": "unknown"},
    ],
)
def test_laptrack_rejects_invalid_adapter_settings(localizations, settings):
    path, _ = localizations
    with pytest.raises(ValueError):
        link_localizations(path, **{"tracker": "laptrack", "save": True, **settings})
    assert not path.with_name("tracking.json").exists()


@pytest.mark.parametrize("dimensions", ["2d", "3d"])
@pytest.mark.parametrize(
    "tracker, workers",
    [("trackpy", 1), ("laptrack", 1), ("laptrack", 2)],
)
def test_close_particles_preserve_ground_truth_through_a_blink(
    nearby_localizations, tracker, workers, dimensions
):
    path, truth = nearby_localizations
    tracks, _ = link_localizations(
        path,
        tracker=tracker,
        dimensions=dimensions,
        search_range_um=(0.5, 0.5, 0.5),
        memory=2,
        max_distance_um=0.5,
        gap_closing_missing_frames=2,
        workers=workers,
        min_length=2,
    )
    # Only a completed Trackpy run with an identity mismatch is an expected
    # failure. Upstream exceptions still fail, and an improvement passes normally.
    actual = particle_memberships(tracks)
    if tracker == "trackpy" and actual != truth:
        pytest.xfail(
            "Trackpy memory assigns B's frame-two detection to the blinking particle A: "
            f"expected {truth}, got {actual}"
        )
    assert actual == truth
