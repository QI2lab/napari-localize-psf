"""Real napari fixtures; no package, detector, or fitter is replaced in tests."""

from __future__ import annotations

import os
from collections.abc import Iterator

import napari
import pytest
from napari.utils._proxies import PublicOnlyProxy
from qtpy.QtCore import QCoreApplication, QEvent


def pytest_configure(config: pytest.Config) -> None:
    """Keep preferences isolated and enforce napari's production main-thread checks."""
    os.environ["NAPARI_CONFIG"] = ""
    os.environ["NAPARI_ENSURE_PLUGIN_MAIN_THREAD"] = "1"


@pytest.fixture(autouse=True)
def plugin_preferences():
    """Reset the real napari settings model without writing user preferences."""
    from napari.settings import get_plugin_settings

    settings = get_plugin_settings("napari-localize-psf")
    settings.config_path = None
    settings.reset()
    yield settings
    settings.reset()


@pytest.fixture
def viewer(qtbot) -> Iterator[PublicOnlyProxy[napari.Viewer]]:
    # Napari's standard viewer factories mock the console/status checker/app
    # model. Retain their production proxy but construct the real Viewer to
    # honor this repository's stricter no-replacement testing policy.
    instance = napari.Viewer(show=False)
    try:
        yield PublicOnlyProxy(instance)
    finally:
        instance.close()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Enforce the repository's unit/integration-only test contract."""
    for item in items:
        if not any(item.get_closest_marker(name) for name in ("unit", "integration")):
            raise pytest.UsageError(f"Test requires a unit or integration marker: {item.nodeid}")


@pytest.fixture
def localizations(tmp_path, request):
    """Serialize simulated physical coordinates as a real localization input table.

    No detector or fitting backend is replaced: these coordinates are the input
    to tracking. Two channels overlap physically; one emitter misses frame two.
    Calibration is anisotropic with a nonzero origin.
    """
    import json

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from napari_localize_psf.config import LocalizationConfig

    spacing, origin = (0.23, 0.115, 0.15), (-2.0, 3.0, -4.0)
    rows = [(0, frame, 4.0) for frame in (0, 1, 3, 4)]
    rows += [(0, frame, 5.0) for frame in range(5)]
    rows += [(1, frame, 4.0) for frame in range(5)]
    rows += [(0, 2, 6.0), (0, 1, float("nan")), (0, 3, 7.0)]
    parameters = [[500, -2 + 0.1 * frame, y, -0.4, 0.15, 0.3, 5] for _, frame, y in rows]
    config = LocalizationConfig(
        input_uri=str(tmp_path / "source.ome.zarr"),
        fit_model=getattr(request, "param", "3d"),
        voxel_size_zyx_um=spacing,
        origin_zyx_um=origin,
    )
    table = pa.table(
        {
            "candidate_ids": np.arange(len(rows)),
            "candidate_timepoints": [frame for _, frame, _ in rows],
            "candidate_channels": [channel for channel, _, _ in rows],
            "fit_params": parameters,
            "success": [True] * 14 + [False, True, True],
            "filter_pass": [True] * 16 + [False],
        }
    ).replace_schema_metadata(
        {b"localize_psf": json.dumps({"metadata": config.model_dump(mode="json")}).encode()}
    )
    path = tmp_path / "localizations.parquet"
    pq.write_table(table, path, row_group_size=3)
    return path, config


@pytest.fixture
def localization_memberships():
    """Known channel/candidate sequences for the three simulated input particles.

    Candidate IDs 0–3 are the channel-zero particle missing frame two; IDs 4–8
    and 9–13 are uninterrupted particles in channels zero and one. Without
    memory/gap closing, the first trajectory must split into two fragments.
    The tuples are sorted independently of the tracker's output particle IDs.
    """
    continuous = ((0, (4, 5, 6, 7, 8)), (1, (9, 10, 11, 12, 13)))
    return {
        0: ((0, (0, 1)), (0, (2, 3)), *continuous),
        1: ((0, (0, 1, 2, 3)), *continuous),
    }


@pytest.fixture
def nearby_localizations(localizations):
    """Two labeled particles in µm, with a blink and competing close detections.

    A is absent at frames one and two. B approaches A's last observed position,
    then remains nearby when A reappears. At frame two, B is 0.1 µm from A's
    remembered position and 0.3 µm from its own previous observation. At frame
    three, A and B are only 0.1 µm apart. The 0.5 µm linking radius admits both
    associations, with no exact distance ties. Labels define the input truth
    before either tracking package runs.
    """
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    path, _ = localizations
    rows = [
        (0, "A", 0.00),
        (0, "B", 0.60),
        (1, "B", 0.40),
        (2, "B", 0.10),
        (3, "A", 0.02),
        (3, "B", 0.12),
    ]
    truth = tuple(
        (0, tuple(index for index, (_, label, _) in enumerate(rows) if label == particle))
        for particle in ("A", "B")
    )
    table = pa.table(
        {
            "candidate_ids": np.arange(len(rows)),
            "candidate_timepoints": [frame for frame, _, _ in rows],
            "candidate_channels": np.zeros(len(rows), dtype=int),
            "fit_params": [[500, x, 4.0, -0.4, 0.15, 0.3, 5] for _, _, x in rows],
            "success": np.ones(len(rows), dtype=bool),
        }
    ).replace_schema_metadata(pq.read_schema(path).metadata)
    pq.write_table(table, path)
    return path, truth
