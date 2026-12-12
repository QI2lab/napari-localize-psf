"""Normalize real tracking output for comparison with independent input labels."""

import pandas as pd


def particle_memberships(tracks: pd.DataFrame) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Return channels and time-ordered candidate IDs, ignoring particle numbering.

    Sorting the trajectory descriptions allows either package to choose its
    own particle IDs and output row order. A tuple retains duplicate predicted
    trajectories, so duplicated detections cannot disappear during comparison.
    """
    return tuple(
        sorted(
            (
                int(channel),
                tuple(int(value) for value in rows.sort_values("frame")["candidate_id"]),
            )
            for (channel, _), rows in tracks.groupby(["channel", "particle"], sort=False)
        )
    )
