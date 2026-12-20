import copy
import math
from pathlib import Path

import pytest
import torch
import yaml

from guandan.algorithms.gae import advantages
from guandan.algorithms.ppo import distribution, surrogate, update
from guandan.envs.take_cards import build, collect, solve, transition
from guandan.inspect_sample import verify


def test_exact():
    q, v = solve()
    assert v == {1:1, 2:1, 3:0, 4:1, 5:1, 6:.5, 7:1}
    assert q[3] == {1:0, 2:-1}
    assert solve({i:[.5,.5] if i>1 else [1] for i in v})[1][2] == 0
    assert transition(1, 1) == (0, 1, None)
    assert transition(3, 1, 2) == (0, -1, 2)
    with pytest.raises(ValueError):
        transition(1, 2)


def row(v, r=0, end=False, seat=0):
    return dict(game_id=1, player_id=seat, old_value=v, reward=r, terminated=end, truncated=False)


def test_gae():
    rows = [row(.3), row(.7), row(1.2, 2, True)]
    advantages(rows, 1, .9)
    for k, values in dict(td_error=[.4,.5,.8], raw_advantage=[1.498,1.22,.8],
                          value_target=[1.798,1.92,2]).items():
        assert [r[k] for r in rows] == pytest.approx(values)


def test_boundary():
    rows = [row(1, 1, True), dict(row(5), truncated=True, bootstrap_value=6),
            row(3), row(42, -1, True, 1), row(4, 3, True)]
    advantages(rows, 1, 1)
    assert [x["raw_advantage"] for x in rows] == [0, 1, 0, -43, -1]
    advantages(rows[:1], 1, 1)
    assert rows[0]["advantage"] == 0
    with pytest.raises(ValueError):
        advantages([], 1, 1)


def test_clip_and_mask():
    best, _, raw, clipped = surrogate(torch.tensor([.42/.35,1.3,1.3]),
                                      torch.tensor([.65,.65,-.65]), .2)
    assert raw[0].item() == pytest.approx(.78)
    assert clipped[0].item() == pytest.approx(.78)
    assert best.tolist() == pytest.approx([.78,.78,-.845])
    pi = distribution(torch.tensor([[1.,100.]]), torch.tensor([[True,False]]))
    assert pi.probs.tolist() == [[1.,0.]] and pi.entropy().item() == 0
    with pytest.raises(ValueError):
        distribution(torch.ones(1,2), torch.zeros(1,2,dtype=torch.bool))


def test_update():
    torch.manual_seed(42)
    cfg = yaml.safe_load(Path("configs/take_cards.yaml").read_text())
    models = build(cfg)
    opts = [torch.optim.Adam(m.parameters(), lr=.002) for m in models]
    rows, _, _ = collect(cfg, models, 0, 0, [])
    advantages(rows, 1, .95)
    old, frozen = copy.deepcopy(models), copy.deepcopy(rows)
    stats, traces = update(rows, models, opts, cfg["training"])
    assert frozen == rows and stats["first_ratio_error"] < 1e-5
    for m, prev in zip(models, old):
        assert any(not torch.equal(a,b) for a,b in zip(m.parameters(),prev.parameters()))
    for t in traces:
        verify(t, cfg["training"])
