"""Collect complete tables with fixed lineups. Store one event stream per table."""

import json
import random
import time
from collections import Counter, defaultdict

import numpy as np
import torch

from guandan._engine import Batch
from guandan.levels import schedule
from guandan.models.history import EventStream
from guandan.evaluate import load_actor
from guandan.training.opponent_pool import select, snapshot as snapshot
from guandan.agents.fixed import choose
from guandan.algorithms.dmc import MonteCarloQ, ranked_values
from guandan.algorithms.ppo import actor_inputs, distribution
from guandan.envs.guandan_env import parse
from guandan.models.base import ValueNet
from guandan.models.cards import CardActor, GLOBAL, OBS, decision


def build(cfg):
    if cfg.get("algorithm") == "dmc":
        return (MonteCarloQ(cfg),)
    central = cfg["critic"]["architecture"] == "centralized_mlp"
    return CardActor(cfg["actor"]), ValueNet(
        GLOBAL if central else OBS, cfg["critic"]["hidden_dims"], central
    )


def evaluate(models):
    return None  # Fixed-deal evaluation uses the saved initial actor.


def settle(tracks, rewards):
    empty = 0
    for seat, track in tracks.items():
        if track:
            track[-1].update(terminated=True, reward=rewards[seat])
        else:
            empty += 1
    return empty


@torch.no_grad()
def collect(cfg, models, version, offset, pool):
    env = cfg["environment"]
    actor = models[0]
    critic = models[1] if len(models) == 2 else None
    rows, lengths, rewards, opponents = [], [], [], Counter()
    wins = doubles = passes = bombs = choices = empty = 0
    inference = enumeration = 0.0
    replay = None
    coverage = defaultdict(lambda: dict(games=0, samples=0))
    frozen = {}
    while len(rows) < cfg["training"]["rollout_samples"]:
        n = env["num_envs"]
        ids = [offset + len(lengths) + i + 1 for i in range(n)]
        seeds = [cfg["seed"] + i - 1 for i in ids]
        if max(seeds) >= 1_000_000_000:
            raise ValueError("training seed overlaps evaluation split")
        first = [(i - 1) % 4 for i in ids]
        teams = [((i - 1) // 4) % 2 for i in ids]
        opposing = [select(cfg, pool) for _ in ids]
        opponents.update(opposing)
        for who in set(opposing) - {"current", "random", "rule"}:
            if who not in frozen:
                frozen[who] = load_actor(who, next(actor.parameters()).device)
        levels = schedule(env["level"], (i - 1 for i in ids))
        games = Batch(seeds, levels, first, env["rust_workers"])
        histories = [EventStream() for _ in ids]
        tracks = [
            {s: [] for s in range(4) if s % 2 == team or foe == "current"}
            for team, foe in zip(teams, opposing)
        ]
        while True:
            t = time.perf_counter()
            views = json.loads(games.views())
            enumeration += time.perf_counter() - t
            if all(v["done"] for v in views):
                break
            if not histories[0] and replay is None:
                replay = dict(
                    game="guandan",
                    game_id=ids[0],
                    seed=seeds[0],
                    level=levels[0],
                    hands=views[0]["hands"],
                    history=histories[0],
                    team=teams[0],
                    opponent=opposing[0],
                )
            picks = [-1] * n
            requests = defaultdict(list)
            for i, v in enumerate(views):
                if v["done"]:
                    continue
                choices += len(v["legal"])
                foe = "current" if v["turn"] in tracks[i] else opposing[i]
                if foe in ("random", "rule"):
                    picks[i] = choose(foe, v["legal"], random)
                else:
                    requests[foe].append(i)
            for who, indices in requests.items():
                batch = [decision(views[i], histories[i]) for i in indices]
                t = time.perf_counter()
                net = actor if who == "current" else frozen[who]
                scores, mask = net(actor_inputs(batch))
                if isinstance(net, MonteCarloQ):
                    # Multinomial accepts nonnegative weights. Float32 sums of
                    # thousands of epsilon-sized terms can differ from 1 by >1e-6.
                    weights = net.probabilities(scores, mask)
                    action = torch.multinomial(weights, 1).flatten()
                    chosen = weights.gather(1, action[:, None]).flatten()
                    logp = (chosen / weights.sum(-1)).log()
                else:
                    pi = distribution(scores, mask)
                    action = pi.sample()
                    logp = pi.log_prob(action)
                if (
                    isinstance(net, MonteCarloQ)
                    and indices[0] == 0
                    and ids[0] == replay["game_id"]
                ):
                    replay.setdefault("q_values", {})[str(len(histories[0]))] = (
                        ranked_values(views[0]["legal"], scores[0], action[0].item())
                    )
                if who != "current":
                    for i, a in zip(indices, action.tolist()):
                        picks[i] = a
                    inference += time.perf_counter() - t
                    continue
                logps = logp.tolist()
                if critic is None:
                    values = scores.gather(1, action[:, None]).flatten().tolist()
                else:
                    values = critic(batch).tolist()
                for i, sample, a, logp, value in zip(
                    indices, batch, action.tolist(), logps, values
                ):
                    picks[i] = a
                    track = tracks[i][sample["player_id"]]
                    sample.update(
                        game_id=ids[i],
                        level=levels[i],
                        policy_version=version,
                        step=len(track) + 1,
                        action_id=sample["legal_actions"][a],
                        action_index=a,
                        old_log_prob=logp,
                        reward=0.0,
                        terminated=False,
                        truncated=False,
                    )
                    sample["old_q" if critic is None else "old_value"] = value
                    track.append(sample)
                inference += time.perf_counter() - t
            games.step(picks)
            for i, a in enumerate(picks):
                if a < 0:
                    continue
                v = views[i]
                key = v["legal"][a]
                kind, _, cards, _ = parse(key)
                passes += kind == 0
                bombs += kind >= 8
                left = v["left"].copy()
                left[v["turn"]] -= len(cards)
                histories[i].append(dict(player=v["turn"], action_id=key, left=left))
        for i, v in enumerate(views):
            if replay["game_id"] == ids[i]:
                replay.update(order=v["order"], rewards=v["rewards"])
            reward = v["rewards"][teams[i]]
            rewards.append(reward)
            wins += reward > 0
            doubles += reward == 1
            lengths.append(len(histories[i]))
            empty += settle(tracks[i], v["rewards"])
            count = coverage[str(levels[i])]
            count["games"] += 1
            for track in tracks[i].values():
                rows.extend(track)
                count["samples"] += len(track)
    n = len(lengths)
    total = sum(lengths)
    return (
        rows,
        replay,
        dict(
            games=n,
            by_level=dict(coverage),
            reward=sum(rewards) / n,
            win_rate=wins / n,
            double_rate=doubles / n,
            mean_length=total / n,
            length_quantiles=np.quantile(lengths, [0.5, 0.95, 1]).tolist(),
            over_window=sum(
                n > cfg["actor"].get("max_sequence_length", 256) for n in lengths
            ),
            legal_mean=choices / total,
            pass_rate=passes / total,
            bomb_rate=bombs / total,
            illegal=0,
            opponents=dict(opponents),
            empty=empty,
            inference_s=inference,
            enumeration_and_io_s=enumeration,
        ),
    )


def finish(path, cfg, state):
    from guandan.evaluate import summarize
    from guandan.compare import probe

    probe(path, cfg["environment"]["level"])
    summarize(path, cfg, state)
