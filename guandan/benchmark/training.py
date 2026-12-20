import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess

import yaml

from guandan.train import train


def swap():
    try:
        return subprocess.check_output(
            ["sysctl", "-n", "vm.swapusage"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/transformer_short.yaml", type=Path)
    p.add_argument("--device")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    path = a.out or Path("experiments") / datetime.now().strftime("BENCH-%Y%m%d-%H%M%S")
    cfg = yaml.safe_load(a.config.read_text())
    if a.device:
        cfg["device"] = a.device
    cfg["rounds"] = a.rounds
    before = swap()
    train(cfg, path)
    metrics = [
        json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()
    ]
    report = dict(
        swap_start=before,
        swap_end=swap(),
        rounds=[
            dict(n=m["new"], backward_s=m["ppo"]["backward_s"], **m["performance"])
            for m in metrics
        ],
    )
    (path / "benchmark.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
