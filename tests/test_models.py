from copy import deepcopy
from pathlib import Path

import pytest
import torch
import yaml

from guandan.algorithms.ppo import distribution
from guandan.envs.guandan_env import GuandanEnv
from guandan.models.cards import CardActor, decision, TOKEN


@pytest.fixture
def actor():
    torch.set_num_threads(2)
    torch.manual_seed(12)
    return CardActor(
        yaml.safe_load(Path("configs/transformer_short.yaml").read_text())["actor"]
    )


def test_hidden_and_candidates(actor):
    env = GuandanEnv()
    env.reset()
    v = env.get_global_state()
    a = decision(v, [])
    v["hands"][1], v["hands"][2] = v["hands"][2], v["hands"][1]
    b = decision(v, [])
    assert (
        a["observation"] == b["observation"] and a["global_state"] != b["global_state"]
    )
    p, q = distribution(*actor([a, b])).probs
    torch.testing.assert_close(p, q)
    b["legal_actions"] = b["legal_actions"][::-1]
    pp = distribution(*actor([b], pad=37)).probs[0]
    torch.testing.assert_close(p, pp[:-37].flip(0))
    assert pp[-37:].sum() == 0


def test_causal(actor):
    x = torch.randn(2, 256, TOKEN)
    with torch.no_grad():
        full = actor.history(x)
        for n in [0, 1, 16, 128, 255]:
            torch.testing.assert_close(
                full[0, n], actor.history(x[:1, :n])[0, n], atol=2e-5, rtol=1e-5
            )
        x[0, 125:] *= 30
        x[1] *= 13
        torch.testing.assert_close(full[0, :126], actor.history(x)[0, :126])
        assert actor.history(torch.randn(1, 278, TOKEN)).shape[1] == 279


def test_grouped_gradients(actor):
    env = GuandanEnv()
    env.reset()
    rows = []
    for _ in range(12):
        rows.append(decision(env.view, env.history))
        env.step(env.get_legal_actions()[-1])
    batched = actor.context(rows, "cpu")
    separate = torch.cat([actor.context([deepcopy(r)], "cpu") for r in rows])
    torch.testing.assert_close(batched, separate, atol=1e-5, rtol=1e-5)
    batched.square().mean().backward()
    assert actor.history.layers[0].qkv.weight.grad.norm() > 0


def test_actor_allowlist_and_stream(actor):
    from guandan.algorithms.ppo import actor_inputs
    from guandan.models.history import EventStream

    env = GuandanEnv()
    env.reset()
    events = EventStream()
    views = []
    for _ in range(16):
        current = decision(env.view, events)
        current.update(reward=-1, action_id="not visible", old_value=123)
        views.append(current)
        env.step(env.get_legal_actions()[0])
        events.append(env.history[-1])
    x = actor_inputs(views)
    assert all(
        set(r)
        == {"observation", "legal_actions", "_history", "history_end", "player_id"}
        for r in x
    )
    a = actor.context(x, "cpu")
    for r in x:
        r["_history"] = list(events)
    torch.testing.assert_close(a, actor.context(x, "cpu"))
