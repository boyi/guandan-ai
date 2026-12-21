"""Evaluate two DMC runs against the rule agent on identical, side-swapped deals."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from guandan.evaluate import match


def paired_summary(reference, candidate):
    """Bootstrap the difference between policies with one unit per shared deal."""
    for key in ("games", "seed", "level", "policy", "b"):
        if reference[key] != candidate[key]:
            raise ValueError(f"unmatched evaluation field: {key}")
    first, second = [np.array(r["paired_rewards"]) for r in (reference, candidate)]
    if first.shape != second.shape or first.shape != (reference["games"] // 2, 2):
        raise ValueError("expected one pair per deal")
    delta = (second > 0).mean(axis=1) - (first > 0).mean(axis=1)
    rng = np.random.default_rng(42)
    estimates = [rng.choice(delta, len(delta)).mean() for _ in range(5000)]
    return dict(
        reference=reference["a"],
        reference_rate=float((first > 0).mean()),
        difference=float(delta.mean()),
        difference_ci95=np.quantile(estimates, [0.025, 0.975]).tolist(),
        reward_difference=float((second - first).mean()),
    )


def checkpoints(root, curve):
    meta = json.loads((root / "metadata.json").read_text())
    if not meta.get("finished"):
        raise ValueError(f"unfinished experiment: {root}")
    if curve:
        for item in meta["pool"]:
            path = root / f"v{item['version']}.pt"
            if not path.is_file():
                raise FileNotFoundError(f"snapshot unavailable in this run: {path}")
            yield path, item["samples"]
    yield root / "actor.pt", meta["samples"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--seed", type=int, default=1_004_100_000)
    parser.add_argument("--games", type=int, default=3328)
    parser.add_argument("--curve", action="store_true")
    args = parser.parse_args()
    if args.games < 26 or args.games % 26 or args.seed < 1_000_000_000:
        parser.error("use a positive multiple of 26 games and held-out seeds")
    torch.set_num_threads(2)
    a = list(checkpoints(args.reference, args.curve))
    b = list(checkpoints(args.candidate, args.curve))
    if len(a) != len(b):
        parser.error("the two runs have different snapshot counts")
    for (old, count_a), (new, count_b) in zip(a, b):
        ref = match(old, "rule", args.games, "all", args.seed)
        result = match(new, "rule", args.games, "all", args.seed)
        result["comparison"] = dict(
            reference_samples=count_a, samples=count_b, **paired_summary(ref, result)
        )
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
