"""Synchronized full Actor timing, including host-side preparation and transfers."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from guandan.models.cards import CardActor, OBS
from guandan.train import device


@torch.inference_mode()
def profile(backend, batch, length, layers, dim, repeats):
    spec = yaml.safe_load(Path("configs/transformer_mappo.yaml").read_text())["actor"]
    spec.update(num_layers=layers, embedding_dim=dim, ff_dim=4 * dim)
    model = CardActor(spec).eval().to(backend)
    actions = [f"1:{c // 4 + 2}:{c}:" for c in range(16)]
    rows = [
        dict(
            _history=[
                dict(player=t % 4, action_id=actions[t % 16], left=[12] * 4)
                for t in range(length)
            ],
            history_end=length,
            player_id=i % 4,
            legal_actions=actions,
            observation=[0.0] * OBS,
        )
        for i in range(batch)
    ]

    def sync():
        if backend != "cpu":
            getattr(torch, backend).synchronize()

    model(rows)
    sync()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(rows)
        sync()
        times.append(time.perf_counter() - start)
    return dict(
        device=backend,
        batch=batch,
        length=length,
        layers=layers,
        dim=dim,
        median_ms=np.median(times) * 1000,
        rows_s=batch / np.median(times),
        repeats=repeats,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--devices",
        nargs="+",
        default=["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"],
    )
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    grid = [(b, 64, 4, 128) for b in [1, 16, 32, 64, 128, 256]]
    grid += [(16, n, 4, 128) for n in [32, 128, 256]]
    grid += [
        (16, 64, layers, d) for layers, d in [(2, 128), (6, 128), (4, 64), (4, 256)]
    ]
    for backend in args.devices:
        for spec in grid:
            print(json.dumps(profile(device(backend), *spec, args.repeats)), flush=True)
