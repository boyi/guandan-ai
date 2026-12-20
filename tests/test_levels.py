import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from guandan._engine import Batch, actions
from guandan.advisor import Advisor, MODELS, ALL_LEVEL_MODELS, code, prepare
from guandan.compare import reconstruct
from guandan.envs.guandan_env import parse
from guandan.evaluate import match, load_actor
from guandan.levels import parse_level, schedule, label
from guandan.train import train
from guandan.training.self_play import build, collect


def test_batch_per_table_level_and_legacy():
    levels = schedule("all", range(104))
    assert (
        Counter(
            (rank, i % 4, (i // 4) % 2) for i, rank in enumerate(levels)
        ).most_common(1)[0][1]
        == 1
    )
    assert schedule("all", range(64)) + schedule("all", range(64, 104)) == levels
    assert schedule("Q", range(2)) == [12, 12]
    assert label(14) == "A"
    for bad in [True, 1, 15, 2.5, "X", None]:
        with pytest.raises(ValueError):
            parse_level(bad)
    with pytest.raises(ValueError):
        Batch([12, 13], [2], [0, 1], 1)
    with pytest.raises(ValueError):
        Batch([12, 13], [14, 15], [0, 1], 1)
    mixed = json.loads(Batch([123] * 13, levels[:13], [1] * 13, 2).views())
    for rank, v in enumerate(mixed, 2):
        fixed = json.loads(Batch([123], rank, [1], 1).views())[0]
        assert v == fixed and v["level"] == rank


@pytest.mark.parametrize("rank", range(2, 15))
def test_level_strength_and_wildcard(rank):
    wild = (rank - 2) * 4 + 2
    other_rank = 3 if rank == 2 else 2
    other = (other_rank - 2) * 4
    keys = actions([wild, other], rank)
    assert f"1:15:{wild}:" in keys
    assert any(
        parse(key) == (2, other_rank, tuple(sorted([wild, other])), (other_rank,))
        for key in keys
    )
    assert not any(parse(key)[0] == 2 for key in actions([wild, 52], rank))
    r, _, _, _ = prepare(
        dict(
            level=label(rank),
            hand=[code(wild), code(other)],
            remaining=[2, 5, 7, 9],
            top=None,
        )
    )
    assert r["legal_actions"] == keys


def config():
    cfg = yaml.safe_load(Path("configs/dmc.yaml").read_text())
    cfg["environment"]["num_envs"] = 13
    cfg["training"].update(rollout_samples=1, epochs=1)
    cfg["evaluation_games"] = 26
    return cfg


def test_mixed_rollout_records_actual_rank():
    torch.set_num_threads(2)
    cfg = config()
    rows, game, stats = collect(cfg, build(cfg), 1, 64, [])
    assert len(stats["by_level"]) == 13
    assert game["level"] == 14
    assert sum(d["samples"] for d in stats["by_level"].values()) == len(rows)
    for r in rows:
        assert r["level"] == 2 + (r["game_id"] - 1) % 13
        assert r["observation"][-18:-5] == [
            float(n == r["level"]) for n in range(2, 15)
        ]
    reconstruct(game, rows[0]["history_end"], rows[0])


def test_paired_levels_cross_batch_boundary():
    boards = []
    stats = match("rule", "random", 104, level="all", record=boards.append)
    assert len(boards) == 104
    assert len(stats["by_level"]) == 13
    matrix = np.array(stats["paired_rewards"])
    for i, (a, b) in enumerate(zip(boards[::2], boards[1::2])):
        assert a["level"] == b["level"] == 2 + i % 13
        assert a["hands"] == b["hands"] and a["team"] != b["team"]
        assert a["history"][0]["player"] == b["history"][0]["player"] == i % 4
    for k, v in stats["by_level"].items():
        block = matrix[int(k) - 2 :: 13]
        assert v["games"] == block.size == 8
        assert v["wins"] == (block > 0).sum()
        assert v["reward"] == pytest.approx(block.mean())


def test_fixed_to_all_resume_and_advisor(tmp_path):
    cfg = config()
    cfg["environment"]["level"] = 2
    old = tmp_path / MODELS["dmc"]
    new = tmp_path / ALL_LEVEL_MODELS["dmc"]
    train(cfg, old, rounds=1)
    previous = torch.load(old / "checkpoint.pt", weights_only=False)
    previous.pop("by_level")  # old checkpoints predate coverage counts
    old_samples = previous["samples"]
    inherited = deepcopy(cfg)
    inherited["environment"]["level"] = "all"
    with pytest.raises(ValueError, match="new experiment"):
        train(inherited, old, previous, 1)
    result = train(inherited, new, previous, 1)
    assert result["by_level"]["2"]["samples"] > old_samples
    assert sum(x["games"] for x in result["by_level"].values()) == result["games"]
    assert sum(x["samples"] for x in result["by_level"].values()) == result["samples"]
    assert result["config"]["environment"]["level"] == "all"
    probe = json.loads((new / "probe.json").read_text())
    assert set(probe["other_levels"]) == set(map(str, range(3, 15)))
    for rank, ref in probe["other_levels"].items():
        view = json.loads(Batch([probe["seed"]], int(rank), [0], 1).views())[0]
        assert list(ref["initial"]) == view["legal"] == list(ref["final"])
        assert sum(ref["final"].values()) == pytest.approx(1.0)
    before = load_actor(old / "actor.pt")
    initial = load_actor(new / "initial.pt")
    assert all(
        torch.equal(v, initial.state_dict()[k]) for k, v in before.state_dict().items()
    )
    ppo = yaml.safe_load(Path("configs/transformer_short.yaml").read_text())
    other = tmp_path / MODELS["mappo"]
    other.mkdir()
    torch.save(dict(config=ppo, actor=build(ppo)[0].state_dict()), other / "actor.pt")
    app = Advisor(tmp_path)
    assert app.versions["dmc"] == new.name
    assert app.models["dmc"].trained_levels == set(range(2, 15))
    assert app.models["mappo"].trained_levels == {2}
    g = json.loads(Batch([123], 12, [0], 1).views())[0]
    hand = [code(c) for c, n in enumerate(g["hands"][0]) for _ in range(n)]
    data = dict(level="Q", hand=hand, history=[])
    assert app.recommend(data)["warnings"]
    actual = app.recommend(dict(data, model="dmc"))
    assert actual["version"] == new.name and not actual["warnings"]
    two = dict(data, level=2, model="dmc")
    assert app.recommend(two)["version"] == old.name
    assert app.recommend(dict(two, model="mappo"))["version"] == other.name
    (old / "actor.pt").unlink()
    assert Advisor(tmp_path).recommend(two)["version"] == new.name
