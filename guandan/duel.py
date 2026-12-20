"""Run a held-out two-team match and publish the actual games to the local viewer."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
import yaml

from guandan.evaluate import match
from guandan.levels import label, parse_level


def duel(a, b, out, *, games=256, level=2, seed=1_000_030_000, names=None):
    level = parse_level(level)
    if seed < 1_000_000_000 or games < 2 or games % 2:
        raise ValueError("use held-out seeds, a level from 2 to 14 and complete pairs")
    names = names or [str(x) for x in (a, b)]
    if len(names) != 2 or names[0] == names[1]:
        raise ValueError("provide two different team names")
    out.mkdir(parents=True, exist_ok=False)
    cfg = dict(game="guandan", duel=list(names), level=level, seed=seed, games=games)
    start = datetime.now().isoformat()
    with (out / "replay.jsonl").open("w") as stream:
        result = match(
            a,
            b,
            games,
            level=level,
            seed=seed,
            record=lambda g: print(json.dumps(g, allow_nan=False), file=stream),
        )
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True))
    (out / "evaluation.json").write_text(json.dumps([result], allow_nan=False))
    wins = round(result["win_rate"] * games)
    ci = result["win_ci95"]
    interval = f"{ci[0]:.1%}–{ci[1]:.1%}" if ci else "样本不足"
    (out / "report.md").write_text(
        f"# {names[0]} 对 {names[1]}\n\n"
        f"级牌 {label(level)}，贪心出牌。{games // 2} 副牌各交换双方一次，首出座位按副轮换。"
        f"发牌种子从 {seed} 开始。\n\n"
        f"|队伍|胜局|胜率|双上|平均团队得分|\n|---|---:|---:|---:|---:|\n"
        f"|{names[0]}|{wins}|{wins / games:.2%}|{result['ranks'].get('win2', 0)}|{result['reward']:+.4f}|\n"
        f"|{names[1]}|{games - wins}|{1 - wins / games:.2%}|{result['ranks'].get('loss2', 0)}|{-result['reward']:+.4f}|\n\n"
        f"{names[0]} 的胜率按整副牌重采样，95% 区间为 {interval}。"
        "区间只反映这两份策略在不同发牌下的波动。\n\n"
        "[逐局收益](evaluation.json) · [全部回放](replay.jsonl)\n"
    )
    # Publish to the read-only dashboard only once every file is complete.
    meta = dict(start=start, finished=datetime.now().isoformat(), rules="gd-single-A")
    (out / "metadata.json").write_text(json.dumps(meta))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-a", required=True)
    parser.add_argument("--agent-b", required=True)
    parser.add_argument("--names", nargs=2)
    parser.add_argument("--games", type=int, default=256)
    parser.add_argument("--level", type=parse_level, default=2)
    parser.add_argument("--seed", type=int, default=1_000_030_000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = duel(
        args.agent_a,
        args.agent_b,
        args.out,
        names=args.names,
        games=args.games,
        level=args.level,
        seed=args.seed,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "paired_rewards"}))


if __name__ == "__main__":
    main()
