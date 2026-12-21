import json

import pytest
import torch

from guandan.algorithms.ppo import actor_rate
from guandan.train import train
from scripts.mappo_experiment import configuration


def test_actor_rate():
    base, decayed = (configuration(v, 2_400_000) for v in (1, 2))
    hp = decayed["training"]
    assert actor_rate(hp, 0) == actor_rate(hp, 500_000) == 0.0003
    assert actor_rate(hp, 1_350_000) == pytest.approx(0.000165)
    assert actor_rate(hp, 2_200_000) == actor_rate(hp, 2_400_000) == 0.00003
    plan = hp.pop("actor_lr_decay")
    assert base == decayed
    for key, value in (("start_samples", -1), ("end_samples", 0), ("final_lr", 0.1)):
        with pytest.raises(ValueError):
            actor_rate(dict(hp, actor_lr_decay={**plan, key: value}), 0)


def test_actor_schedule_resume(tmp_path):
    cfg = configuration(2, 500)
    cfg["environment"].update(num_envs=2, level=3)
    cfg["evaluation_games"] = 2
    hp = cfg["training"]
    hp.update(rollout_samples=1, ppo_epochs=1)
    full = train(cfg, tmp_path / "direct", rounds=2)
    path = tmp_path / "resumed"
    one = train(cfg, path, rounds=1)
    saved = torch.load(path / "checkpoint.pt", weights_only=False)
    split = train(cfg, path, saved, rounds=1)
    metrics = [
        json.loads(s)["ppo"] for s in (path / "metrics.jsonl").read_text().splitlines()
    ]
    assert (
        metrics[1]["actor_lr"]
        == actor_rate(hp, one["samples"])
        < metrics[0]["actor_lr"]
    )
    assert metrics[1]["critic_lr"] == metrics[0]["critic_lr"] == 0.0003
    assert (path / "replay.jsonl").read_bytes() == (
        tmp_path / "direct/replay.jsonl"
    ).read_bytes()
    for a, b in zip(full["models"], split["models"]):
        # Multi-threaded attention gradients may differ by a float32 rounding step.
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)
