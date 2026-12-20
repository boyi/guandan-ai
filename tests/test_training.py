from pathlib import Path
import random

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
    cfg["self_play"].update(checkpoint_interval_samples=100,current_policy_ratio=0,
                            recent_opponent_ratio=1,historical_opponent_ratio=0,rule_agent_ratio=0)
    assert select(cfg,[]) == "current"
    models = build(cfg)
    rows, replay, stats = collect(cfg, models, 0, 0, [])
    assert len(group_seats(rows))==8
    for t in group_seats(rows):
        if t[0]["game_id"]==1:
            assert t[-1]["reward"]==replay["rewards"][t[0]["player_id"]]
        assert t[-1]["terminated"] and not any(r["reward"] for r in t[:-1])
        assert all(r["_history"][r["history_end"]]["player"]==r["player_id"] for r in t)
    state = dict(iteration=1, samples=110, pool=[])
    snapshot(cfg,tmp_path,models[0],state,110)
    rows, replay, stats = collect(cfg, models, 2, 0, state["pool"])
    assert {r["player_id"] for r in rows}=={0,2}
    assert all(r["policy_version"]==2 for r in rows)
    assert {e["player"] for e in replay["history"]} == set(range(4))
    assert stats["opponents"]=={str(tmp_path/"v1.pt"):2}


def test_resume(tmp_path):
    cfg = yaml.safe_load(Path("configs/take_cards.yaml").read_text())
    direct = train(cfg, tmp_path/"direct", rounds=2)
    train(cfg, tmp_path/"split", rounds=1)
    saved = torch.load(tmp_path/"split/checkpoint.pt",weights_only=False)
    split = train(cfg,tmp_path/"split",saved,1)
    assert split["samples"] == direct["samples"]
    for a,b in zip(split["models"],direct["models"]):
        assert all(torch.equal(a[k],b[k]) for k in a)
