"""One step spans two decisions by the same seat."""

from collections import defaultdict

import numpy as np


def group_seats(rows):
    tracks = defaultdict(list)
    for row in rows:
        tracks[row["game_id"], row["player_id"]].append(row)
    return list(tracks.values())


def advantages(rows, gamma, lam, normalize=True):
    if not rows:
        raise ValueError("empty rollout")
    for track in group_seats(rows):
        following = None
        for row in reversed(track):
            if row["terminated"]:
                nv, tail = 0.0, 0.0
            elif row["truncated"]:
                nv, tail = row["bootstrap_value"], 0.0
            elif following is not None:
                nv, tail = following["old_value"], following["raw_advantage"]
            else:
                raise ValueError("missing bootstrap or terminal reward")
            delta = row["reward"] + gamma * nv - row["old_value"]
            a = delta + gamma * lam * tail
            row.update(
                next_old_value=nv,
                td_error=delta,
                next_gae=tail,
                raw_advantage=a,
                value_target=a + row["old_value"],
            )
            following = row
    values = np.array([r["raw_advantage"] for r in rows])
    if not np.isfinite(values).all():
        raise ValueError("invalid advantage")
    mean, scale = float(values.mean()), max(float(values.std()), 1e-8)
    z = (values - mean) / scale
    for row, normalized in zip(rows, z):
        row.update(
            advantage_mean=mean,
            advantage_scale=scale,
            normalized_advantage=float(normalized),
            advantage=float(normalized) if normalize else row["raw_advantage"],
        )
