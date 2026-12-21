"""Matched deals, both sides, confidence interval resampled at the deal level."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from guandan._engine import Batch
from guandan.algorithms.dmc import MonteCarloQ, ranked_values
from guandan.algorithms.ppo import actor_inputs
from guandan.models.history import EventStream
from guandan.agents.fixed import choose
from guandan.envs.guandan_env import parse
from guandan.levels import label, parse_level, schedule
from guandan.models.cards import CardActor, decision


def load_actor(path, backend="cpu"):
    data = torch.load(path, map_location="cpu", weights_only=False)
    cfg = data["config"]
    actor = (
        MonteCarloQ(cfg, samples=data.get("samples", 0))
        if cfg.get("algorithm") == "dmc"
        else CardActor(cfg["actor"])
    )
    actor.load_state_dict(data["actor"] if "actor" in data else data["models"][0])
    actor.trained_levels = {
        int(k) for k, v in data.get("by_level", {}).items() if v["samples"] > 0
    }
    if not actor.trained_levels:
        # Legacy exports predate per-level counts and used a single fixed rank.
        old = parse_level(cfg["environment"]["level"])
        if old != "all":
            actor.trained_levels.add(old)
    return actor.to(backend).eval()


@torch.no_grad()
def match(a, b, games, level=2, seed=1_000_000_000, sample=False, *, record=None):
    if games < 2 or games % 2:
        raise ValueError("games must be even")
    level = parse_level(level)
    pair_levels = schedule(level, range(games // 2))
    agents = [k if str(k) in ("random", "rule") else load_actor(k) for k in (a, b)]
    ranks = Counter()
    rewards = []
    follow = [0, 0]
    pass_count = [0, 0]
    for begin in range(0, games, 64):
        ns = range(begin, min(begin + 64, games))
        seeds = [seed + i // 2 for i in ns]
        rngs = [
            [random.Random(j + (1 - side) * 2**32) for side in range(2)] for j in seeds
        ]
        levels = [pair_levels[i // 2] for i in ns]
        env = Batch(seeds, levels, [i // 2 % 4 for i in ns], 4)
        histories = [EventStream() for _ in ns]
        boards = []
        while True:
            views = json.loads(env.views())
            if record is not None and not boards:
                boards = [
                    dict(
                        game="guandan",
                        game_id=begin + i + 1,
                        seed=seeds[i],
                        level=levels[i],
                        team=i % 2,
                        hands=v["hands"],
                        history=histories[i],
                        q_values={},
                    )
                    for i, v in enumerate(views)
                ]
            if all(v["done"] for v in views):
                break
            requests, picks = defaultdict(list), [-1] * len(views)
            for i, v in enumerate(views):
                if v["done"]:
                    continue
                side = (v["turn"] + i) % 2
                if isinstance(agents[side], str):
                    picks[i] = choose(agents[side], v["legal"], rngs[i][side])
                else:
                    requests[side].append(i)
            for side, ix in requests.items():
                batch = [decision(views[i], histories[i]) for i in ix]
                net = agents[side]
                logits, mask = net(actor_inputs(batch))
                masked = logits.masked_fill(~mask, -torch.inf)
                if sample:
                    probs = (
                        net.probabilities(logits, mask)
                        if isinstance(net, MonteCarloQ)
                        else masked.softmax(-1)
                    )
                    for i, p in zip(ix, probs.tolist()):
                        picks[i] = rngs[i][side].choices(range(len(p)), weights=p)[0]
                else:
                    for i, choice in zip(ix, masked.argmax(-1).tolist()):
                        picks[i] = choice
                if boards and isinstance(net, MonteCarloQ):
                    for i, scores in zip(ix, logits):
                        boards[i]["q_values"][str(len(histories[i]))] = ranked_values(
                            views[i]["legal"], scores, picks[i]
                        )
            env.step(picks)
            for i, j in enumerate(picks):
                if j < 0:
                    continue
                v = views[i]
                key = v["legal"][j]
                if v["top"] is not None and len(v["legal"]) > 1:
                    side = (v["turn"] + i) % 2
                    follow[side] += 1
                    pass_count[side] += parse(key)[0] == 0
                left = v["left"].copy()
                left[v["turn"]] -= len(parse(key)[2])
                histories[i].append(dict(player=v["turn"], action_id=key, left=left))
        for i, v in enumerate(views):
            if record is not None:
                record(dict(**boards[i], order=v["order"], rewards=v["rewards"]))
            reward = v["rewards"][i % 2]
            rewards.append(reward)
            ranks[
                ("win" if reward > 0 else "loss") + str(5 - round(3 * abs(reward)))
            ] += 1
    matrix = np.asarray(rewards).reshape(-1, 2)
    by_level = {}
    for rank in sorted(set(pair_levels)):
        block = matrix[np.array(pair_levels) == rank]
        by_level[str(rank)] = dict(
            games=block.size,
            wins=int((block > 0).sum()),
            win_rate=float((block > 0).mean()),
            reward=float(block.mean()),
            doubles=int((block == 1).sum()),
        )
    units = (matrix > 0).mean(axis=1)
    rng = np.random.default_rng(42)
    estimates = [rng.choice(units, len(units)).mean() for _ in range(2000)]
    return dict(
        a=str(a),
        b=str(b),
        games=games,
        deals=len(units),
        seed=seed,
        level=level,
        by_level=by_level,
        policy="sample" if sample else "greedy",
        can_beat=follow,
        optional_pass=pass_count,
        optional_pass_rate=[p / n if n else None for p, n in zip(pass_count, follow)],
        win_rate=units.mean(),
        reward=matrix.mean(),
        ranks=dict(ranks),
        win_ci95=np.quantile(estimates, [0.025, 0.975]).tolist()
        if len(units) > 1
        else None,
        paired_rewards=matrix.tolist(),
    )


def summarize(path, cfg, state):
    games = cfg["evaluation_games"]
    level = cfg["environment"]["level"]
    if parse_level(level) == "all":
        # Finish a full cycle so each rank has equally many paired deals.
        games = 26 * ((games + 25) // 26)
    data = [
        match(path / name, foe, games, cfg["environment"]["level"])
        for foe in ["random", "rule"]
        for name in ["initial.pt", "actor.pt"]
    ]
    data.append(
        match(
            path / "actor.pt", path / "initial.pt", games, cfg["environment"]["level"]
        )
    )
    (path / "evaluation.json").write_text(json.dumps(data, ensure_ascii=False))
    records = [
        json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()
    ]
    elapsed = sum(r["performance"]["total_s"] for r in records)
    with (path / "report.md").open("w") as f:
        method = (
            "DMC" if cfg.get("algorithm") == "dmc" else cfg["critic"]["architecture"]
        )
        print(
            f"# {path.name} · {cfg['actor']['architecture']} / {method}\n",
            file=f,
        )
        print(
            f"级牌 {label(level)}。本实验新增 {sum(r['new'] for r in records)} 次决策，累计 {state['samples']} 次。采样和更新 {elapsed:.3f} 秒。"
            f"每项 {games // 2} 组同牌换边，双方均贪心出牌。\n",
            file=f,
        )
        for r in data:
            print(
                f"- {Path(r['a']).name} 对 {Path(r['b']).name} 胜率 {r['win_rate']:.1%}，"
                f"团队收益 {r['reward']:.3f}，胜率区间 {r['win_ci95']}",
                file=f,
            )
        print(
            "\n|级牌|本次训练局数|新增决策|每项评估局数|起始版对规则|最终版对规则|最终版对起始版|",
            file=f,
        )
        print("|---|---:|---:|---:|---:|---:|---:|", file=f)
        for rank, score in data[-1]["by_level"].items():
            parts = [r["rollout"].get("by_level", {}).get(rank, {}) for r in records]
            n = sum(v.get("games", 0) for v in parts)
            count = sum(v.get("samples", 0) for v in parts)
            rates = "|".join(
                f"{row['by_level'][rank]['win_rate']:.1%}" for row in data[2:]
            )
            print(f"|{label(rank)}|{n}|{count}|{score['games']}|{rates}|", file=f)
        print("\n同牌换边，分级样本较少，单个级牌的胜率可能波动较大。", file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--agent-a", required=True)
    p.add_argument("--agent-b", required=True)
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--level", type=parse_level, default=2)
    p.add_argument("--seed", type=int, default=1_000_000_000)
    p.add_argument("--sample", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    print(
        json.dumps(
            match(
                args.agent_a,
                args.agent_b,
                args.games,
                args.level,
                args.seed,
                args.sample,
            )
        )
    )
