import json
import random
from http.client import HTTPConnection
from threading import Thread

import pytest
import torch
import yaml
from pathlib import Path

from guandan.advisor import (
    Advisor,
    MODEL_VERSION,
    card_id,
    code,
    describe,
    prepare,
    positions,
)
from guandan.assist_server import server
from guandan.envs.guandan_env import GuandanEnv, relative
from guandan.levels import label
from guandan.models.cards import decision, token
from guandan.training.self_play import build


def test_live_seats_match_engine():
    """Every decision is viewed from the active seat, never from the dealer."""
    rng = random.Random(76)
    game = GuandanEnv()
    game.reset(seed=151, level=7, first=2)
    while not game.is_terminal():
        view = game.view
        s = game.current_player()
        hand = [code(c) for c, n in enumerate(view["hands"][s]) for _ in range(n)]
        events = []
        for item in game.history:
            fields = describe(item["action_id"])
            events.append(
                dict(
                    player=(item["player"] - s) % 4,
                    cards=fields["cards"],
                    kind=fields["kind"],
                    wild=fields["wild"],
                )
            )
        actual, _, mode, _ = prepare(
            dict(
                level="7",
                hand=hand,
                remaining=relative(view["left"], s),
                history=events,
            )
        )
        expected = decision(view, game.history)
        assert mode == "mappo" and "global_state" not in actual
        assert actual["observation"] == expected["observation"]
        assert actual["legal_actions"] == expected["legal_actions"]
        assert [token(e, 0) for e in actual["_history"]] == [
            token(e, s) for e in game.history
        ]
        game.step(rng.choice(view["legal"]))


def test_skydive_guide_example():
    guide = Path("guandan/web/advisor/skydive.txt").read_text()
    state = json.loads(guide.split("\n\n")[1])
    row, _, mode, warnings = prepare(state)
    assert mode == "mappo" and not warnings
    assert row["_history"][-1]["left"] == [25, 27, 27, 23]
    assert row["legal_actions"][0] == "0:0::"
    with pytest.raises(ValueError, match="轮到"):
        prepare(dict(state, history=state["history"][:-1]))
    state["history"][-1] = "上家:过"
    assert "0:0::" not in prepare(state)[0]["legal_actions"]


def test_cards_duplicate_positions_and_wilds():
    assert [card_id(code(i)) for i in range(54)] == list(range(54))
    assert [code(card_id(c)) for c in ["♠A", "红心2", "小王", "大王", "D10"]] == [
        "AS",
        "2H",
        "BJ",
        "RJ",
        "10D",
    ]
    data = dict(
        level=2,
        hand="AS KD AS 3C",
        remaining=[4, 10, 10, 10],
        top=dict(player="left", cards="KS KC"),
    )
    row, hand, model, warnings = prepare(data)
    assert model == "mappo" and any("空历史" in msg for msg in warnings)
    assert row["legal_actions"] == ["0:0::", "2:14:51,51:"]
    assert positions(hand, row["legal_actions"][1]) == [1, 3]
    data["top"] = dict(player="partner", cards="2H 2H")
    with pytest.raises(ValueError, match="声明不唯一"):
        prepare(data)
    data["top"]["wild"] = ["K", "K"]
    assert prepare(data)[0]["legal_actions"] == row["legal_actions"]
    assert describe("2:13:2,44:13")["wild"] == ["K"]


def test_special_combinations_and_validation():
    data = dict(
        level="2",
        hand="5S 6S 7S 8S 9S",
        remaining=[5, 11, 13, 15],
        top={"player": "right", "cards": "4S 4C 4D 4H 4S"},
    )
    assert [describe(k)["kind"] for k in prepare(data)[0]["legal_actions"]] == [
        "过牌",
        "同花顺",
    ]
    data["top"]["cards"] += " 4C"
    assert prepare(data)[0]["legal_actions"] == ["0:0::"]
    for change in [
        dict(hand="QS KS"),
        dict(hand="5S 5S 5S 7S 9S"),
        dict(remaining=[5, 0, 6, 0]),
        dict(played="5D"),
        dict(model="unknown"),
        dict(level=15),
        dict(hand="5S 6S ? 8S 9S"),
        dict(top={"player": "self", "cards": "5C"}),
        dict(top={"player": "left", "cards": "6H JS"}),
        dict(top={"player": "left", "cards": "5S 5S"}),
        dict(remaining=[5, 11, 13]),
        dict(history=[]),
        dict(history=[dict(player="left", cards=[])]),
        dict(history=[dict(player="right", cards="3S")]),
        dict(filename="other.pt"),
    ]:
        with pytest.raises(ValueError):
            prepare(dict(data, **change))
    data.pop("top")
    with pytest.raises(ValueError):
        prepare(data)


def test_local_advisor_http(tmp_path):
    torch.set_num_threads(2)
    cfg = yaml.safe_load(Path("configs/transformer_mappo.yaml").read_text())
    root = tmp_path / MODEL_VERSION
    root.mkdir()
    coverage = {str(level): dict(samples=1) for level in range(2, 15)}
    torch.save(
        dict(actor=build(cfg)[0].state_dict(), config=cfg, by_level=coverage),
        root / "actor.pt",
    )
    app = server(Advisor(tmp_path), 0)
    worker = Thread(target=app.serve_forever, daemon=True)
    worker.start()

    def send(data, status=200, **extra):
        conn = HTTPConnection("127.0.0.1", app.server_port, timeout=5)
        conn.request(
            "POST",
            "/api/recommend",
            json.dumps(data),
            {"Content-Type": "application/json", **extra},
        )
        response = conn.getresponse()
        assert response.status == status
        payload = json.loads(response.read())
        conn.close()
        return payload

    try:
        conn = HTTPConnection("127.0.0.1", app.server_port, timeout=5)
        conn.request("GET", "/api/health")
        health = json.loads(conn.getresponse().read())
        conn.close()
        assert health["models"] == health["level_two"] == {"mappo": "MAPPO-SCRATCH-001"}
        assert len(health["trained_levels"]["mappo"]) == 13
        data = dict(
            level=2,
            hand="5S",
            remaining=[1, 3, 5, 3],
            top={"player": "left", "cards": "RJ"},
        )
        r = send(data)
        assert r["action"] == "pass" and not r["positions"] and not r["cards"]
        assert r["score_type"] == "probability" and r["score"] == 1
        assert r["version"] == MODEL_VERSION and r["model"] == "mappo"
        assert any("空历史" in msg for msg in r["warnings"])
        legacy = send(dict(data, model="dmc"))
        assert legacy["version"] == MODEL_VERSION and legacy["model"] == "mappo"
        assert any("DMC" in msg for msg in legacy["warnings"])
        r = send(dict(data, top=None))
        assert r["action"] == "play" and r["positions"] == [1] and r["cards"] == ["5S"]
        assert send(dict(data, hand="?"), 422)["action"] == "stop"
        assert send(data, 403, Origin="http://example.org")["action"] == "stop"
        g = GuandanEnv()
        g.reset()
        hand = [code(c) for c, n in enumerate(g.view["hands"][0]) for _ in range(n)]
        r = send(dict(level=2, hand=hand, top=None, remaining=[27] * 4))
        assert r["model"] == "mappo" and r["score_type"] == "probability"
        assert r["action_id"] in g.view["legal"]
        for level in range(2, 15):
            g.reset(level=level)
            r = send(dict(level=label(level), hand=hand, history=[]))
            assert r["version"] == MODEL_VERSION and not r["warnings"]
            assert r["action_id"] in g.view["legal"]
    finally:
        app.shutdown()
        worker.join()
        app.server_close()
