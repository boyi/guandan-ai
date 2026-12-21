"""Evaluate finished MAPPO checkpoints on shared deals and replay direct duels."""

import argparse
import json
from pathlib import Path

import torch
import yaml

from guandan.algorithms.ppo import actor_rate
from guandan.duel import duel
from guandan.evaluate import match
from guandan.inspect_sample import read
from scripts.audit_duel import audit
from scripts.compare_dmc import paired_summary
from scripts.mappo_experiment import configuration


def training_summary(path, version, budget):
    cfg = yaml.safe_load((path / "config.yaml").read_text())
    meta = json.loads((path / "metadata.json").read_text())
    rows = list(read(path / "metrics.jsonl"))
    if (
        cfg != configuration(version, budget)
        or not meta.get("finished")
        or not rows
        or meta["target_samples"] != budget
        or meta["samples"] != rows[-1]["samples"]
    ):
        raise ValueError(f"incomplete or mismatched run {path}")
    total = 0
    for i, row in enumerate(rows, 1):
        p = row["ppo"]
        hp = cfg["training"]
        if (
            row["iteration"] != i
            or row["samples"] != total + row["new"]
            or p["actor_lr"] != actor_rate(hp, total)
            or p["critic_lr"] != hp["critic_lr"]
            or row["rollout"]["illegal"]
            or len(row["rollout"]["by_level"]) != 13
            or total >= budget
        ):
            raise ValueError(f"inconsistent rollout or rate in {path}, round {i}")
        total = row["samples"]
    if total < budget:
        raise ValueError(f"budget not reached in {path}")

    def updates(items):
        return dict(
            rounds=len(items),
            early_stops=sum(r["ppo"]["early_stop"] is not None for r in items),
            epochs=sum(r["ppo"]["optimized"] for r in items)
            / sum(r["new"] for r in items),
        )

    return dict(
        version=version,
        experiment=path.name,
        git=meta["git"],
        samples=total,
        seed=meta["seed"],
        encoding=meta["encoding"],
        parameters=meta["parameters"],
        games=sum(r["rollout"]["games"] for r in rows),
        seconds=sum(r["performance"]["total_s"] for r in rows),
        start_lr=rows[0]["ppo"]["actor_lr"],
        end_lr=rows[-1]["ppo"]["actor_lr"],
        training=updates(rows),
        last_30=updates(rows[-30:]),
    )


def snapshot(path):
    first = json.loads((path / "metadata.json").read_text())["pool"][0]
    return path / f"v{first['version']}.pt", first["samples"]


def report(result):
    return {
        k: result[k]
        for k in ("a", "b", "games", "seed", "win_rate", "win_ci95", "ranks", "reward")
    } | dict(wins=round(result["win_rate"] * result["games"]))


def compare(runs, out, games=1664, budget=2_400_000):
    if (
        len(runs) != 4
        or games < 26
        or games % 26
        or games > 200_000
        or budget < 500_000
    ):
        raise ValueError(
            "expected four runs, at least one snapshot and balanced paired deals"
        )
    results = [training_summary(p, i, budget) for i, p in enumerate(runs, 1)]
    out.mkdir(parents=True, exist_ok=False)
    for stage, seed, n in [
        ("first_snapshot", 1_005_300_000, min(games, 832)),
        ("final", 1_005_100_000, games),
    ]:
        measured = []
        for i, (run, entry) in enumerate(zip(runs, results)):
            path, count = (
                snapshot(run)
                if stage == "first_snapshot"
                else (run / "actor.pt", entry["samples"])
            )
            r = match(path, "rule", n, "all", seed)
            entry[stage] = dict(samples=count, **report(r))
            if i:
                r["comparison"] = dict(
                    reference_samples=results[0][stage]["samples"],
                    samples=count,
                    **paired_summary(measured[0], r),
                )
                entry[stage]["comparison"] = r["comparison"]
            if i == 3:
                # V4 vs V3 isolates the schedule with remaining-hand features on.
                # V4 vs V2 compares features with the schedule on.
                entry[stage]["vs_v3"] = paired_summary(measured[2], r)
                entry[stage]["vs_v2"] = paired_summary(measured[1], r)
            measured.append(r)
            with (out / f"{stage}.jsonl").open("a") as f:
                print(json.dumps(r, allow_nan=False), file=f)
            print(stage, run, entry[stage]["wins"], "/", n, flush=True)

    for run, entry in zip(runs[1:], results[1:]):
        tag = f"V{entry['version']}"
        dest = out.with_name(f"{out.name}-{tag}-V1")
        a, b = run / "actor.pt", runs[0] / "actor.pt"
        result = duel(
            a, b, dest, games=games, level="all", seed=1_005_200_000, names=[tag, "V1"]
        )
        entry["duel"] = report(result)
        entry["audit"] = audit(dest)
        print(dest, entry["duel"]["wins"], "/", games, flush=True)
    (out / "summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", nargs=4, type=Path, required=True, metavar=("V1", "V2", "V3", "V4")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=1664)
    parser.add_argument("--samples", type=int, default=2_400_000)
    args = parser.parse_args()
    torch.set_num_threads(2)
    compare(args.runs, args.out, args.games, args.samples)
