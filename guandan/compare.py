"""Rebuild a sampled board from the deal seed before comparing actor snapshots."""

import argparse
import json
from pathlib import Path

import torch

from guandan.algorithms.dmc import MonteCarloQ
from guandan.algorithms.ppo import actor_inputs, distribution
from guandan.envs.guandan_env import GuandanEnv
from guandan.evaluate import load_actor
from guandan.inspect_sample import read
from guandan.models.cards import decision


def reconstruct(replay, end, sample=None):
    env = GuandanEnv()
    env.reset(replay["seed"], replay["level"], replay["history"][0]["player"])
    if env.view["hands"] != replay["hands"]:
        raise ValueError("incompatible seed or engine")
    if not 0 <= end < len(replay["history"]):
        raise ValueError("history_end outside game")
    for event in replay["history"][:end]:
        if env.current_player() != event["player"]:
            raise ValueError("player mismatch")
        env.step(event["action_id"])
        if env.view["left"] != event["left"]:
            raise ValueError("replay mismatch")
    row = decision(env.view, env.history)
    chosen = replay["history"][end]
    if (
        chosen["player"] != row["player_id"]
        or chosen["action_id"] not in row["legal_actions"]
    ):
        raise ValueError("decision mismatch")
    if sample is not None:
        for k in (
            "observation",
            "global_state",
            "legal_actions",
            "player_id",
            "history_end",
        ):
            if sample[k] != row[k]:
                raise ValueError(f"incompatible sample {k}")
        if (
            row["legal_actions"][sample["action_index"]] != sample["action_id"]
            or sample["action_id"] != chosen["action_id"]
        ):
            raise ValueError("selected action mismatch")
    return row


@torch.no_grad()
def compare(row, paths, *, q_values=False):
    predictions = {}
    for path in paths:
        actor = load_actor(path)
        scores, mask = actor(actor_inputs([row]))
        if q_values:
            if not isinstance(actor, MonteCarloQ):
                raise ValueError("Q estimates require DMC weights")
            values = scores
        elif isinstance(actor, MonteCarloQ):
            values = actor.probabilities(scores, mask)
        else:
            values = distribution(scores, mask).probs
        predictions[str(path)] = dict(zip(row["legal_actions"], values[0].tolist()))
    return predictions


def probe(root):
    env = GuandanEnv()
    env.reset(1_000_000_000)
    policies = compare(decision(env.view, []), [root / "initial.pt", root / "actor.pt"])
    (root / "probe.json").write_text(
        json.dumps(
            dict(
                seed=1_000_000_000,
                level=2,
                initial=policies[str(root / "initial.pt")],
                final=policies[str(root / "actor.pt")],
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--game", type=int, default=1)
    p.add_argument("--history-end", type=int, default=0)
    p.add_argument("--actors", type=Path, nargs="+", required=True)
    p.add_argument(
        "--q-values",
        action="store_true",
        help="Show DMC action values instead of sampling probabilities",
    )
    a = p.parse_args()
    replay = next(
        g for g in read(a.experiment / "replay.jsonl") if g["game_id"] == a.game
    )
    row = reconstruct(replay, a.history_end)
    print(json.dumps(compare(row, a.actors, q_values=a.q_values)))
