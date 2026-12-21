import json
from pathlib import Path

import pytest
import torch
import yaml

from guandan._engine import actions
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
from scripts.audit_duel import audit, suit_controls
from scripts.compare_dmc import paired_summary
from scripts.compare_finishes import compare_finishes, positions


def config():
    cfg = yaml.safe_load(Path("configs/dmc.yaml").read_text())
    cfg["environment"]["num_envs"] = 2
    cfg["training"]["rollout_samples"] = 1
    cfg["evaluation_games"] = 2
    return cfg


def test_dmc_sample_schedule_and_fixed_config():
    fixed = config()["training"]
    assert dmc.rates(fixed, 2_400_000) == (0.0005, 0.1)
    hp = yaml.safe_load(Path("configs/dmc_decay.yaml").read_text())["training"]
    assert dmc.rates(hp, 0) == dmc.rates(hp, 1_000_000) == (0.0005, 0.1)
    assert dmc.rates(hp, 1_600_000) == pytest.approx((0.000275, 0.055))
    assert dmc.rates(hp, 2_200_000) == dmc.rates(hp, 2_500_000) == (0.00005, 0.01)
    for changes in [
        dict(start_samples=-1),
        dict(end_samples=1_000_000),
        dict(final_epsilon=0.2),
        dict(final_lr=0),
        dict(final_lr=0.1),
        dict(final_epsilon=-0.1),
    ]:
        with pytest.raises(ValueError):
            dmc.rates(dict(hp, linear_decay={**hp["linear_decay"], **changes}), 0)


def test_dmc_decay_resume_and_export(tmp_path):
    cfg = config()
    cfg["environment"]["level"] = 2
    cfg["self_play"]["checkpoint_interval_samples"] = 1
    hp = cfg["training"]
    hp["linear_decay"] = dict(
        start_samples=0, end_samples=1000, final_lr=0.00005, final_epsilon=0.01
    )
    full = train(cfg, tmp_path / "full", rounds=2)
    path = tmp_path / "split"
    first = train(cfg, path, rounds=1)
    lr, eps = dmc.rates(hp, first["samples"])
    assert eps < hp["epsilon"] and lr < hp["actor_lr"]
    for name in ("v1.pt", "checkpoint.pt", "actor.pt"):
        assert load_actor(path / name).epsilon == pytest.approx(eps)
    saved = torch.load(path / "checkpoint.pt", weights_only=False)
    second = train(cfg, path, saved, rounds=1)
    metrics = data(path)["metrics"]
    assert metrics[0]["dmc"]["epsilon"] == hp["epsilon"]
    assert metrics[1]["dmc"]["epsilon"] == pytest.approx(eps)
    assert metrics[1]["dmc"]["actor_lr"] == pytest.approx(lr)
    assert second["samples"] == full["samples"]
    for key, weight in full["models"][0].items():
        torch.testing.assert_close(weight, second["models"][0][key], atol=0, rtol=0)


def test_paired_deal_difference():
    ref = dict(
        games=4,
        seed=42,
        level="all",
        policy="greedy",
        a="baseline",
        b="rule",
        paired_rewards=[[1, -1], [-1, -1]],
    )
    candidate = dict(ref, a="decay", paired_rewards=[[1, 1], [1, -1]])
    summary = paired_summary(ref, candidate)
    assert summary["reference_rate"] == 0.25
    assert summary["difference"] == 0.5
    # Both pairs improved by exactly one game. Resampling individual seats
    # instead of intact pairs would create spurious variation here.
    assert summary["difference_ci95"] == [0.5, 0.5]
    assert summary["reward_difference"] == 1
    with pytest.raises(ValueError, match="seed"):
        paired_summary(ref, dict(candidate, seed=12))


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
    checked = audit(out, (model, other))
    assert checked["teams"]["DMC"]["wins"] == 4 * result["win_rate"]
    reverse = match(other, model, 4, seed=result["seed"])
    assert reverse["paired_rewards"] == [
        [-second, -first] for first, second in result["paired_rewards"]
    ]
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


def test_duel_audit_rejects_mislabeled_results(tmp_path):
    root = tmp_path / "audit"
    result = duel("rule", "random", root, games=26, level="all")
    checked = audit(root)
    assert sum(t["wins"] for t in checked["teams"].values()) == 26
    path = root / "replay.jsonl"
    lines = path.read_text().splitlines()
    game = json.loads(lines[1])
    for key, value, error in [
        ("team", 0, "pair"),
        ("rewards", [0] * 4, "rewards"),
        ("order", game["order"][::-1], "order"),
    ]:
        changed = lines.copy()
        changed[1] = json.dumps({**game, key: value})
        path.write_text("\n".join(changed) + "\n")
        with pytest.raises(ValueError, match=error):
            audit(root)
    path.write_text("\n".join(lines) + "\n")
    result["by_level"]["14"]["doubles"] += 1
    (root / "evaluation.json").write_text(json.dumps([result]))
    with pytest.raises(ValueError, match="level results"):
        audit(root)


def test_ordinary_heart_two_control_preserves_choices():
    # With diamonds and hearts in hand and both clubs played, only spades fit.
    obs = dict(
        level=12, hand=[0, 1, 1, 0] + [0] * 50, played=[2, 1, 1, 1] + [0] * 50, top=None
    )
    moves = actions([1, 2], 12)
    ((control, legal),) = suit_controls(obs, moves)
    assert control["hand"][:4] == [0, 1, 0, 1] and obs["hand"][:4] == [0, 1, 1, 0]
    assert legal == actions([1, 3], 12) and len(legal) == len(moves) == 3
    assert not list(suit_controls(dict(obs, level=2), actions([1, 2], 2)))
    # This replacement would turn an ordinary straight into a straight flush.
    hand = [2, 7, 11, 15, 19]
    obs["played"][1] = 2
    obs["hand"] = [hand.count(c) for c in range(54)]
    assert not list(suit_controls(obs, actions(hand, 12)))


def test_compare_finish_opportunities_on_identical_boards(tmp_path):
    torch.set_num_threads(2)
    path = tmp_path / "duel"
    model = tmp_path / "dmc.pt"
    cfg = config()
    torch.manual_seed(42)
    torch.save(dict(config=cfg, actor=build(cfg)[0].state_dict()), model)
    duel(model, "rule", path, names=["DMC", "rule"], games=26, level="all")
    counts = audit(path)["teams"]["DMC"]
    cases = list(positions(path, "DMC"))
    assert cases and all(
        len(r["_history"]) == r["history_end"] and "global_state" not in r
        for _, rows in cases
        for r in rows
    )
    assert len(cases) == counts["with_2H_can_finish"] + counts["without_2H_can_finish"]
    stats = compare_finishes(cases, load_actor(model))
    assert (
        stats["finished"]
        == len(cases) - counts["with_2H_missed"] - counts["without_2H_missed"]
    )
    ppo = build(yaml.safe_load(Path("configs/mappo.yaml").read_text()))[0]
    follow = compare_finishes(cases, ppo)
    assert follow["opportunities"] == stats["opportunities"]
    assert follow.get("suit_controls", 0) == sum(len(rows) > 1 for _, rows in cases)
