import json

import numpy as np
import pytest
import torch
import yaml

from guandan._engine import actions, remaining
from guandan.algorithms.ppo import actor_rate
from guandan.envs.guandan_env import GuandanEnv
from guandan.evaluate import load_actor
from guandan.models.cards import actor_row, decision, encode, remaining_features
from guandan.train import train
from guandan.training.self_play import build
from scripts.compare_mappo import training_summary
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


def test_training_summary_checks_effective_epochs_and_rate(tmp_path):
    cfg = configuration(2, 500)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            dict(
                finished=True,
                samples=520,
                target_samples=500,
                seed=42,
                encoding="v1",
                git=None,
                parameters=[12, 5],
            )
        )
    )
    rows = [
        dict(
            iteration=i + 1,
            samples=n,
            new=n - before,
            rollout=dict(illegal=0, games=13, by_level={j: {} for j in range(2, 15)}),
            performance=dict(total_s=1),
            ppo=dict(
                actor_lr=actor_rate(cfg["training"], before),
                critic_lr=0.0003,
                optimized=updated,
                early_stop=stop,
            ),
        )
        for i, (n, before, updated, stop) in enumerate(
            [(200, 0, 800, None), (520, 200, 240, dict(kl=0.03))]
        )
    ]
    log = tmp_path / "metrics.jsonl"
    log.write_text("\n".join(map(json.dumps, rows)))
    stats = training_summary(tmp_path, 2, 500)
    assert stats["training"] == dict(rounds=2, early_stops=1, epochs=2.0)
    rows[1]["ppo"]["actor_lr"] = 0.0003
    log.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="inconsistent"):
        training_summary(tmp_path, 2, 500)


@pytest.mark.parametrize("version", [2, 4])
def test_actor_schedule_resume(tmp_path, version):
    cfg = configuration(version, 500)
    # Avoid parallel gradient reductions when comparing every float exactly.
    cfg["cpu_threads"] = 1
    cfg["actor"].update(num_layers=1, embedding_dim=32, ff_dim=64)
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
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    if version == 4:
        exported = load_actor(path / "actor.pt")
        assert exported.remaining.abs().max() > 0
        torch.testing.assert_close(exported.state_dict(), split["models"][0])
        assert (
            json.loads((path / "metadata.json").read_text())["encoding"]
            == "v1-remaining"
        )


def test_factorial_and_initial_policy():
    torch.set_num_threads(2)
    env = GuandanEnv()
    env.reset(2026, level=11)
    a = decision(env.view, env.history)
    cfgs = [configuration(v, 2_400_000) for v in range(1, 5)]
    for cfg in cfgs:
        torch.manual_seed(cfg["seed"])
        actor, critic = build(cfg)
        if cfg is cfgs[0]:
            base, value = actor, critic
        torch.testing.assert_close(actor([a]), base([a]), rtol=0, atol=0)
        torch.testing.assert_close(
            critic.state_dict(), value.state_dict(), rtol=0, atol=0
        )
    for cfg in cfgs[2:]:
        assert cfg["actor"].pop("remaining_hand") is True
    assert cfgs[:2] == cfgs[2:]

    # Use a nonzero projection: hidden hands and padding must still have no effect.
    actor.remaining.data.normal_()
    view = env.get_global_state()
    view["hands"][1], view["hands"][2] = view["hands"][2], view["hands"][1]
    b = decision(view, [])
    b["legal_actions"].reverse()
    scores, mask = actor([a, b], pad=4)
    assert not mask[:, -4:].any()
    torch.testing.assert_close(scores[0, :-4], scores[1, :-4].flip(0))


def test_remaining_features_aaa22():
    cards = [48, 50, 51, 0, 1]
    legal = actions(cards, 2) + ["0:0::"]
    obs = dict(
        hand=[cards.count(i) for i in range(54)],
        played=[0] * 54,
        top=None,
        remaining=[5, 8, 3, 2],
        level=2,
        owner=0,
        lead=True,
    )
    row = actor_row(obs, 0, legal, [])
    x = np.asarray([encode(key) for key in legal], dtype=np.float32)
    features = remaining_features([row], x, np.zeros(len(x), dtype=int))
    for i, key in enumerate(legal):
        np.testing.assert_array_equal(features[i, :54] + x[i, :54], obs["hand"])
        left = int(features[i, :54].sum())
        assert features[i, 61] == pytest.approx(left / 27)
        assert features[i, 62] == (left == 0)
        # A single leaves four cards in two ranks. AA leaves A22, but
        # playing the pair of twos leaves a single triple.
        if left == 0:
            moves = 0
        elif left == 4 or key.startswith("2:14:"):
            moves = 2
        else:
            moves = 1
        assert features[i, 54] == pytest.approx(moves / 15)
        assert features[i, 63] == (moves == 1)


def test_remaining_wilds_bombs_and_runs():
    # Q level: heart Q can fill in 3-4-5-6, an ordinary heart 2 cannot fill a gap.
    assert remaining([42, 4, 8, 12, 16], 12, [[]])[0][0] == 1
    assert remaining([2, 4, 8, 16, 20], 12, [[]])[0][0] == 5
    assert remaining([52, 52, 53, 53], 13, [[], [52]]) == [
        bytes([1, 0, 0, 1, 0, 0, 0]),
        bytes([2, 1, 0, 0, 0, 1, 0]),
    ]
    assert remaining([48, 0, 4, 8, 12], 7, [[], [0]])[1][-1] == 1
    assert remaining([8, 9, 10, 11, 42], 12, [[8]])[0][2:6] == bytes([1, 0, 0, 1])
    assert remaining([8, 8, 9, 9, 10, 10, 11, 11, 2, 2], 2, [[]])[0][0] == 1
    with pytest.raises(ValueError):
        remaining([2], 2, [[2, 2]])
