"""Matched diagnostic for the sharp greedy regression on the first full rollout."""

import json
import sys
from pathlib import Path

import torch

from guandan.evaluate import match


if __name__ == "__main__":
    torch.set_num_threads(2)
    path = Path(sys.argv[1])
    games = int(sys.argv[2])
    for sample in [False, True]:
        for name in ["initial.pt", "actor.pt"]:
            print(
                json.dumps(match(path / name, "random", games, sample=sample)),
                flush=True,
            )
    print(json.dumps(match(path / "actor.pt", "rule", games)), flush=True)
    print(json.dumps(match(path / "actor.pt", path / "initial.pt", games)), flush=True)
