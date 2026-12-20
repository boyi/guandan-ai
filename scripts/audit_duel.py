"""Audit a saved two-model duel without using the batch turn or scoring code."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import torch
import yaml

from guandan._engine import actions
from guandan.advisor import target
from guandan.algorithms.dmc import MonteCarloQ
from guandan.compare import predict
from guandan.envs.guandan_env import parse, relative
from guandan.evaluate import load_actor
from guandan.models.cards import actor_row


def check(ok, where, field):
    if not ok:
        raise ValueError(f"{where}: inconsistent {field}")


def suit_controls(obs, legal):
    """Exchange a single ordinary 2H with an unseen two, preserving every declaration."""
    counts = obs["hand"]
    if obs["level"] == 2 or counts[2] != 1:
        return
    for suit in (0, 1, 3):
        if counts[suit] or obs["played"][suit] == 2:
            continue
        new = counts.copy()
        new[2], new[suit] = 0, 1
        hand = [c for c, count in enumerate(new) for _ in range(count)]
        moves = actions(hand, obs["level"], target(obs["top"]))
        expected = set()
        for k in legal:
            kind, power, ids, wild = parse(k)
            cards = tuple(sorted(suit if c == 2 else c for c in ids))
            expected.add((kind, power, cards, wild))
        if set(map(parse, moves)) == expected:
            yield dict(obs, hand=new), moves


def compare_suits(model, obs, seat, legal, history, stats):
    """Compare PPO probability mass on all ways to go out, one vote per decision."""
    n = sum(obs["hand"])

    def finish(state, moves):
        dist = predict(model, actor_row(state, seat, moves, history))
        return sum(p for key, p in dist.items() if len(parse(key)[2]) == n)

    other = [finish(state, moves) for state, moves in suit_controls(obs, legal)]
    if other:
        stats["suit_controls"] += 1
        stats["original_finish_prob"] += finish(obs, legal)
        stats["swapped_finish_prob"] += sum(other) / len(other)


@torch.inference_mode()
def verify_choices(actor, rows, game):
    # Rebatch by deal and seat. No global state or cached transformer inputs.
    if not rows:
        return
    scores, mask = actor([row for row, _ in rows])
    for (row, key), values, allowed in zip(rows, scores, mask):
        chosen = values[row["legal_actions"].index(key)]
        peak = values[allowed].max()
        check(
            torch.isclose(chosen, peak, rtol=1e-5, atol=1e-5).item(),
            (game, row["history_end"] + 1),
            "greedy choice",
        )


def audit_game(g, first, team, counts, models):
    gid, level = g["game_id"], g["level"]
    hands = [hand.copy() for hand in g["hands"]]
    check(
        len(hands) == 4
        and all(len(h) == 54 and sum(h) == 27 and min(h) >= 0 for h in hands)
        and all(sum(cards) == 2 for cards in zip(*hands)),
        gid,
        "deck",
    )
    played = [0] * 54
    left = [27] * 4
    history, order = [], []
    rows = [[], []]
    turn = owner = first
    top = None
    waiting = set()
    for step, event in enumerate(g["history"], 1):
        where = (gid, step)
        check(
            event["player"] == turn
            and len(order) < 3
            and not (len(order) == 2 and order[0] % 2 == order[1] % 2),
            where,
            "turn",
        )
        seat = turn
        side = int(seat % 2 != team)
        stats = counts[side]
        key = event["action_id"]
        hand = [c for c, n in enumerate(hands[seat]) for _ in range(n)]
        legal = actions(hand, level, target(top))
        check(key in legal, where, "move")
        if models:
            obs = dict(
                hand=hands[seat],
                played=played,
                top=top,
                level=level,
                remaining=relative(left, seat),
                owner=(owner - seat) % 4,
                lead=top is None,
            )
            rows[side].append((actor_row(obs, seat, legal, history), key))
        ids = parse(key)[2]
        stats["turns"] += 1
        if len(hand) <= 10 and any(len(parse(a)[2]) == len(hand) for a in legal):
            missed = len(ids) < len(hand)
            stats["can_finish"] += 1
            stats["missed"] += missed
            if level != 2:
                # Card id 2 is the two of hearts, an ordinary card in these deals.
                group = "with_2H" if 2 in hand else "without_2H"
                stats[group + "_can_finish"] += 1
                stats[group + "_missed"] += missed
                if models and 2 in hand and not isinstance(models[side], MonteCarloQ):
                    compare_suits(models[side], obs, seat, legal, history, stats)
            if not order:
                stats["missed_first"] += missed
            if len(order) == 1 and order[0] % 2 == seat % 2:
                stats["missed_double"] += missed
        if ids:
            for c in ids:
                hands[seat][c] -= 1
                played[c] += 1
            left[seat] -= len(ids)
            if not left[seat]:
                order.append(seat)
            owner, top = seat, key
            waiting = {s for s, n in enumerate(left) if n and s != seat}
        else:
            waiting.remove(seat)
        check(event["left"] == left, where, "remaining cards")
        history.append(dict(player=seat, action_id=key, left=left.copy()))
        if waiting:
            turn = min(waiting, key=lambda s: (s - seat) % 4)
        else:
            top = None
            turn = owner if left[owner] else (owner + 2) % 4
    check(len(order) in (2, 3), gid, "finish")
    if len(order) == 3:
        order.append(next(s for s, n in enumerate(left) if n))
    else:
        check(order[0] % 2 == order[1] % 2, gid, "double")
    check(order == g["order"], gid, "order")
    partner_place = order.index((order[0] + 2) % 4) + 1
    unit = {2: 1.0, 3: 2 / 3, 4: 1 / 3}[partner_place]
    awards = [unit if s % 2 == order[0] % 2 else -unit for s in range(4)]
    check(awards == g["rewards"], gid, "rewards")
    winner = int(order[0] % 2 != team)
    counts[winner]["wins"] += 1
    counts[winner]["doubles"] += partner_place == 2
    for actor, batch in zip(models, rows):
        verify_choices(actor, batch, gid)
    return awards[team], ("win" if winner == 0 else "loss") + str(partner_place)


def audit(path, actors=()):
    cfg = yaml.safe_load((path / "config.yaml").read_text())
    (result,) = json.loads((path / "evaluation.json").read_text())
    check(len(actors) in (0, 2), path, "actor count")
    check(
        result["policy"] == "greedy"
        and result["seed"] == cfg["seed"]
        and result["level"] == cfg["level"],
        path,
        "configuration",
    )
    models = [load_actor(p) for p in actors]  # never load paths from replay metadata
    counts = [Counter(), Counter()]
    ranks = Counter()
    rewards = []
    first_hands = None
    by_level = defaultdict(list)
    with (path / "replay.jsonl").open() as stream:
        for i, line in enumerate(stream):
            g = json.loads(line)
            pair, team = divmod(i, 2)
            level = 2 + pair % 13 if cfg["level"] == "all" else cfg["level"]
            check(
                g["game_id"] == i + 1
                and g["team"] == team
                and g["level"] == level
                and g["seed"] == cfg["seed"] + pair,
                i + 1,
                "pair",
            )
            if team:
                check(g["hands"] == first_hands, i + 1, "swapped deal")
            else:
                first_hands = g["hands"]
            reward, rank = audit_game(g, pair % 4, team, counts, models)
            rewards.append(reward)
            by_level[str(level)].append(reward)
            ranks[rank] += 1
    n = len(rewards)
    check(
        n == cfg["games"] == result["games"] and n > 0 and n % 2 == 0,
        path,
        "game count",
    )
    check(
        result["paired_rewards"] == [rewards[i : i + 2] for i in range(0, n, 2)],
        path,
        "pair rewards",
    )
    check(
        result["ranks"] == dict(ranks)
        and counts[0]["wins"] / n == result["win_rate"]
        and math.isclose(math.fsum(rewards) / n, result["reward"], abs_tol=1e-12),
        path,
        "summary",
    )
    if "by_level" in result:
        check(result["by_level"].keys() == by_level.keys(), path, "levels")
        for rank, block in by_level.items():
            saved = result["by_level"][rank]
            wins = sum(x > 0 for x in block)
            check(
                saved["games"] == len(block)
                and saved["wins"] == wins
                and saved["win_rate"] == wins / len(block)
                and saved["doubles"] == block.count(1)
                and math.isclose(
                    math.fsum(block) / len(block), saved["reward"], abs_tol=1e-12
                ),
                rank,
                "level results",
            )
    for stats in counts:
        if stats["suit_controls"]:
            for field in ("original_finish_prob", "swapped_finish_prob"):
                stats[field] /= stats["suit_controls"]
    return dict(
        games=n,
        seed=cfg["seed"],
        checked_models=bool(models),
        teams=dict(zip(cfg["duel"], counts)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--actors", nargs=2, type=Path, help="Trusted local weights, in duel order"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(audit(args.path, args.actors or ()), indent=2))
