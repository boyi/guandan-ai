import json
from pathlib import Path

import pytest
import torch
import yaml

from guandan.algorithms import dmc
from guandan.algorithms.ppo import actor_inputs
from guandan.compare import compare, reconstruct
from guandan.dashboard import data
from guandan.duel import duel
from guandan.envs.guandan_env import GuandanEnv
from guandan.evaluate import load_actor, match
from guandan.models.cards import decision
from guandan.train import train
from guandan.training.self_play import build, collect


def config():
    cfg = yaml.safe_load(Path("configs/dmc.yaml").read_text())
    cfg["environment"]["num_envs"] = 2
    cfg["training"]["rollout_samples"] = 1
    cfg["evaluation_games"] = 2
    return cfg


def test_team_targets_across_games():
    def event(game, seat, reward=None):
        return dict(
            game_id=game,
            player_id=seat,
            terminated=reward is not None,
            truncated=False,
            reward=reward or 0,
        )

    rows = [event(1, 0), event(2, 0, 1), event(1, 1, -2 / 3), event(1, 0, 2 / 3)]
    dmc.targets(rows)
    assert [r["return"] for r in rows] == [2 / 3, 1, -2 / 3, 2 / 3]
    with pytest.raises(ValueError):
        dmc.targets(rows[:-1])


def test_mask_epsilon_and_selected_score():
    net = dmc.MonteCarloQ(config())
    q = torch.tensor([[-0.7, -0.1, 0.0], [0.1, 0.1, 0.1]])
    mask = torch.tensor([[True, True, False], [True, False, False]])
    prob = net.probabilities(q, mask)
    torch.testing.assert_close(prob, torch.tensor([[0.05, 0.95, 0.0], [1.0, 0.0, 0.0]]))
    many = torch.zeros((2, 8192))
    valid = torch.arange(8192)[None, :] < torch.tensor([2786, 8000])[:, None]
    weights = net.probabilities(many, valid)
    assert (weights[~valid] == 0).all()
    assert (torch.multinomial(weights, 16) < valid.sum(-1)[:, None]).all()
    g = GuandanEnv()
    g.reset()
    row = decision(g.view, [])
    x = actor_inputs([row])[0]
    assert "global_state" not in x
    scores, _ = net([x])
    key = x["legal_actions"][-1]
    sampled, _ = net([dict(x, legal_actions=[key])])
    torch.testing.assert_close(scores[0, -1], sampled[0, 0])
    assert (scores.abs() <= 1).all()
    assert key in dmc.ranked_values(
        x["legal_actions"], scores[0], len(x["legal_actions"]) - 1
    )


def test_fixed_opponent_rows_and_update():
    cfg = config()
    del cfg["self_play"]
    cfg["opponent"] = "rule"
    (net,) = build(cfg)
    rows, replay, _ = collect(cfg, (net,), 0, 0, [])
    dmc.targets(rows)
    assert {r["player_id"] for r in rows} == {0, 2}
    assert all(r["return"] == replay["rewards"][0] for r in rows if r["game_id"] == 1)
    assert all("old_q" in r and "old_value" not in r for r in rows)
    keys = [r["legal_actions"].copy() for r in rows]
    old = net.score[-1].weight.detach().clone()
    metrics = dmc.update(
        rows, (net,), (torch.optim.Adam(net.parameters()),), cfg["training"]
    )
    assert metrics["optimized"] == len(rows) * cfg["training"]["epochs"]
    assert not torch.equal(old, net.score[-1].weight)
    assert [r["legal_actions"] for r in rows] == keys


def test_training_resume_and_mixed_duel(tmp_path):
    cfg = config()
    root = tmp_path / "training"
    first = train(cfg, root, target_samples=1)
    assert first["iteration"] == 1 and len(first["models"]) == 1
    saved = torch.load(root / "checkpoint.pt", weights_only=False)
    with pytest.raises(ValueError):
        train(cfg, root, saved, target_samples=first["samples"])
    final = train(cfg, root, saved, rounds=1)
    assert final["iteration"] == 2 and final["samples"] > first["samples"]
    assert "dmc" in data(root)["metrics"][-1]
    model = root / "actor.pt"
    net = load_actor(model)
    assert isinstance(net, dmc.MonteCarloQ)
    ppo_cfg = yaml.safe_load(Path("configs/mappo.yaml").read_text())
    other = tmp_path / "ppo.pt"
    torch.save(dict(config=ppo_cfg, actor=build(ppo_cfg)[0].state_dict()), other)
    out = tmp_path / "duel"
    result = duel(model, other, out, games=4, names=["DMC", "MAPPO"])
    assert result == match(model, other, 4, seed=result["seed"])
    assert data(out)["evaluation"] == [result]
    games = [
        json.loads(line) for line in (out / "replay.jsonl").read_text().splitlines()
    ]
    assert len(games) == 4
    for a, b in zip(games[::2], games[1::2]):
        assert a["hands"] == b["hands"] and a["seed"] == b["seed"]
        assert a["team"] == 0 and b["team"] == 1
        assert a["history"][0]["player"] == b["history"][0]["player"]
    for i, g in enumerate(games):
        assert result["paired_rewards"][i // 2][i % 2] == g["rewards"][g["team"]]
        for j, h in enumerate(g["history"]):
            values = g["q_values"].get(str(j))
            if h["player"] % 2 == g["team"]:
                assert values[h["action_id"]] == max(values.values())
            else:
                assert values is None
        step = int(next(iter(g["q_values"])))
        row = reconstruct(g, step)
        scores = net(actor_inputs([row]))[0][0].tolist()
        assert list(compare(row, [model], q_values=True)[str(model)].values()) == scores
        for key, v in g["q_values"][str(step)].items():
            assert scores[row["legal_actions"].index(key)] == pytest.approx(v, abs=2e-5)
    with pytest.raises(FileExistsError):
        duel(model, other, out, games=2)
    with pytest.raises(ValueError, match="DMC"):
        compare(row, [other], q_values=True)
    with pytest.raises(ValueError):
        duel(model, other, tmp_path / "bad", games=3)
