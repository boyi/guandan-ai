"""Reproduce the fixed and variable learning rate MAPPO runs."""

import argparse
from pathlib import Path

import yaml

from guandan.train import train


def configuration(version, samples):
    if version not in (1, 2) or samples < 24:
        raise ValueError("invalid MAPPO experiment")
    cfg = yaml.safe_load(Path("configs/transformer_mappo.yaml").read_text())
    cfg.update(rounds=160, evaluation_games=416)
    if version == 2:
        cfg["training"]["actor_lr_decay"] = dict(
            start_samples=samples * 5 // 24,
            end_samples=samples * 22 // 24,
            final_lr=0.00003,
        )
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, choices=(1, 2), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=2_400_000)
    args = parser.parse_args()
    train(
        configuration(args.version, args.samples), args.out, target_samples=args.samples
    )


if __name__ == "__main__":
    main()
