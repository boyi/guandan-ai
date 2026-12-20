"""Rescore the same finish opportunities across policies, including suit controls."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
import yaml

from guandan.algorithms.dmc import MonteCarloQ
from guandan.compare import predict
from guandan.envs.guandan_env import GuandanEnv, parse
from guandan.evaluate import load_actor
from guandan.models.cards import actor_row
from scripts.audit_duel import suit_controls


def positions(path, name):
    """Replay only public history and the acting hand into each policy."""
    teams = yaml.safe_load((path / "config.yaml").read_text())["duel"]
    index = teams.index(name)
    game = GuandanEnv()
    with (path / "replay.jsonl").open() as stream:
        for line in stream:
            g = json.loads(line)
            if g["level"] == 2:
                continue
            game.reset(g["seed"], g["level"], g["history"][0]["player"])
            if game.view["hands"] != g["hands"]:
                raise ValueError("incompatible deal")
            for event in g["history"]:
                seat = game.current_player()
                if seat != event["player"]:
                    raise ValueError("incompatible turn")
                n = game.view["left"][seat]
                if seat % 2 == (g["team"] ^ index) and n <= 10:
                    legal = game.get_legal_actions()
                    if any(len(parse(key)[2]) == n for key in legal):
                        obs = game.get_observation(seat)
                        variants = [(obs, legal), *suit_controls(obs, legal)]
                        history = game.history.copy()
                        rows = [
                            actor_row(o, seat, moves, history) for o, moves in variants
                        ]
                        yield n, rows
                game.step(event["action_id"])


def compare_finishes(cases, model):
    """Report greedy choices separately from a PPO actor's probability mass."""
    dmc = isinstance(model, MonteCarloQ)
    hits, paired, swapped = [], [], []
    for n, rows in cases:
        values = predict(model, rows[0], q_values=dmc)
        hits.append(len(parse(max(values, key=values.get))[2]) == n)
        if len(rows) > 1 and not dmc:

            def mass(dist):
                return sum(p for k, p in dist.items() if len(parse(k)[2]) == n)

            paired.append(mass(values))
            swapped.append(mean(mass(predict(model, row)) for row in rows[1:]))
    result = dict(opportunities=len(hits), finished=sum(hits))
    if paired:
        result.update(
            suit_controls=len(paired), original=mean(paired), swapped=mean(swapped)
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("duel", type=Path)
    parser.add_argument("--team", required=True)
    parser.add_argument("--actors", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cases = list(positions(args.duel, args.team))
    for path in args.actors:
        print(
            json.dumps(
                dict(actor=str(path), **compare_finishes(cases, load_actor(path)))
            ),
            flush=True,
        )
