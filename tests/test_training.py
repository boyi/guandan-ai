from pathlib import Path

import torch
import yaml

from guandan.algorithms.gae import group_seats
from guandan.training.opponent_pool import select, snapshot
from guandan.training.self_play import build, collect
from guandan.train import train


def config():
    return yaml.safe_load(Path("configs/self_play.yaml").read_text())


def test_pool_and_reward(tmp_path):
    cfg = config()
    cfg["environment"]["num_envs"] = 2
    cfg["training"]["rollout_samples"] = 1
    cfg["self_play"].update(
        checkpoint_interval_samples=100,
        current_policy_ratio=0,
        recent_opponent_ratio=1,
        historical_opponent_ratio=0,
        rule_agent_ratio=0,
    )
    assert select(cfg, []) == "current"
    models = build(cfg)
    rows, replay, stats = collect(cfg, models, 0, 0, [])
    assert len(group_seats(rows)) == 8
    for t in group_seats(rows):
        if t[0]["game_id"] == 1:
            assert t[-1]["reward"] == replay["rewards"][t[0]["player_id"]]
        assert t[-1]["terminated"] and not any(r["reward"] for r in t[:-1])
        assert all(
            r["_history"][r["history_end"]]["player"] == r["player_id"] for r in t
        )
    state = dict(iteration=1, samples=110, pool=[])
    snapshot(cfg, tmp_path, models[0], state, 110)
    rows, replay, stats = collect(cfg, models, 2, 0, state["pool"])
    assert {r["player_id"] for r in rows} == {0, 2}
    assert all(r["policy_version"] == 2 for r in rows)
    assert {e["player"] for e in replay["history"]} == set(range(4))
    assert stats["opponents"] == {str(tmp_path / "v1.pt"): 2}


def test_resume(tmp_path):
    cfg = yaml.safe_load(Path("configs/take_cards.yaml").read_text())
    direct = train(cfg, tmp_path / "direct", rounds=2)
    train(cfg, tmp_path / "split", rounds=1)
    saved = torch.load(tmp_path / "split/checkpoint.pt", weights_only=False)
    split = train(cfg, tmp_path / "split", saved, 1)
    assert split["samples"] == direct["samples"]
    for a, b in zip(split["models"], direct["models"]):
        assert all(torch.equal(a[k], b[k]) for k in a)


def test_reconstruction_and_trace(tmp_path):
    import json
    import pytest
    from guandan.algorithms.gae import advantages
    from guandan.algorithms.ppo import update
    from guandan.inspect_sample import verify
    from guandan.compare import reconstruct

    cfg = config()
    torch.set_num_threads(2)
    cfg["environment"]["num_envs"] = 1
    cfg["training"].update(rollout_samples=1, ppo_epochs=1)
    models = build(cfg)
    rows, replay, _ = collect(cfg, models, 0, 0, [])
    advantages(rows, 1, 0.95)
    optimizers = [torch.optim.Adam(m.parameters()) for m in models]
    _, traces = update(rows, models, optimizers, cfg["training"])
    for t in traces:
        verify(t, cfg["training"])
        sample = t["sample"]
        reconstruct(json.loads(json.dumps(replay)), sample["history_end"], sample)
    sample["legal_actions"] = ["fake"]
    with pytest.raises(ValueError):
        reconstruct(replay, sample["history_end"], sample)
