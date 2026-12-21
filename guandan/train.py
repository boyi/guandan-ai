"""Run complete rollouts, commit checkpoints only at round boundaries."""

import argparse
from copy import deepcopy
import json
import platform
import random
import resource
import subprocess
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from guandan.algorithms.gae import advantages, group_seats
from guandan.algorithms.ppo import actor_rate, update
from guandan.training.checkpoint import atomic, encoding, restore, rng_state
from guandan.levels import parse_level


def device(name):
    available = {
        "cpu": True,
        "mps": torch.backends.mps.is_available(),
        "cuda": torch.cuda.is_available(),
    }
    if name == "auto":
        name = next(k for k in ("cuda", "cpu") if available[k])
    if not available.get(name):
        raise RuntimeError(f"{name} unavailable, detected {available}")
    return name


def dump(path, obj, append=False):
    with path.open("a" if append else "w") as f:
        print(json.dumps(obj, ensure_ascii=False, allow_nan=False), file=f)


def diagnostics(rows):
    out = {}
    groups = {"all": rows}
    for track in group_seats(rows):
        groups.setdefault(str(track[0]["player_id"]), []).extend(track)
    for seat, group in groups.items():
        for key in ("old_value", "raw_advantage", "value_target"):
            x = np.array([r[key] for r in group])
            out[f"{seat}/{key}"] = dict(
                mean=x.mean(), q=np.quantile(x, [0.05, 0.5, 0.95]).tolist()
            )
    y = np.array([r["value_target"] for r in rows])
    pred = np.array([r["old_value"] for r in rows])
    out["explained_variance"] = (
        float(1 - (y - pred).var() / y.var()) if y.var() > 0 else None
    )
    return out


def log_scalars(writer, data, step, path=""):
    for k, v in data.items():
        if isinstance(v, dict):
            log_scalars(writer, v, step, path + k + "/")
        elif isinstance(v, (int, float)):
            writer.add_scalar(path + k, v, step)


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def report(path, before, after, visits):
    with (path / "report.md").open("w") as f:
        print("# 七张牌 · CPU 基线\n", file=f)
        print(
            "固定七张先手，对手均匀随机。检验 PPO 是否提高起点精确期望。概率按合法动作顺序排列。\n",
            file=f,
        )
        print(
            "|余牌|合法|Q*|最优|次数|π 初始|π 训练后|Vπ 初→末|V*|Critic 初→末|", file=f
        )
        print("|---|---|---|---|---|---|---|---|---|---|", file=f)
        for x, y, count in zip(before, after, visits):

            def fmt(p):
                return ", ".join(f"{a:.5f}" for a in p)

            print(
                f"|{y['n']}|{y['legal']}|{fmt(y['q'].values())}|{y['best']}|{count}|"
                f"{fmt(x['policy'])}|{fmt(y['policy'])}|{x['exact']:.5f} → {y['exact']:.5f}|"
                f"{y['optimal']}|{x['critic']:.4f} → {y['critic']:.4f}|",
                file=f,
            )
        print(
            f"\n共 {sum(visits)} 个决策。起点精确收益变化 {after[-1]['exact'] - before[-1]['exact']:+.5f}。"
            "六张从未访问，网络输出来自参数共享。单种子不足以判断稳定性，下一项可验证多种子方差。",
            file=f,
        )


def train(cfg, path, resume=None, rounds=None, target_samples=None):
    if target_samples is not None and target_samples <= (resume or {}).get(
        "samples", 0
    ):
        raise ValueError("target_samples must exceed the current sample count")
    algorithm = cfg.get("algorithm", "ppo")
    if algorithm not in ("ppo", "dmc") or (
        algorithm == "dmc" and cfg["game"] != "guandan"
    ):
        raise ValueError("unsupported algorithm for this game")
    if resume and algorithm != resume["config"].get("algorithm", "ppo"):
        raise ValueError("cannot switch algorithms on resume")
    if "linear_decay" in cfg["training"] and algorithm != "dmc":
        raise ValueError("linear_decay is only supported for DMC")
    if "actor_lr_decay" in cfg["training"]:
        if algorithm != "ppo":
            raise ValueError("actor_lr_decay is only supported for PPO")
        actor_rate(cfg["training"], 0)
    if algorithm == "dmc":
        from guandan.algorithms import dmc

        dmc.rates(cfg["training"], 0)
        if cfg["training"]["epochs"] < 1 or cfg["training"]["minibatch_samples"] < 1:
            raise ValueError("empty Monte Carlo update")
    if cfg["game"] not in {"take", "guandan"}:
        raise ValueError("unknown environment")
    if (
        cfg.get("environment", {}).get("num_envs", 1) < 1
        or cfg["training"]["rollout_samples"] < 1
    ):
        raise ValueError("empty rollout configuration")
    if cfg["dtype"] != "float32":
        raise ValueError("only float32 tested")
    backend = device(cfg["device"])
    torch.set_num_threads(cfg.get("cpu_threads", 2))
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if cfg["game"] == "take":
        from guandan.envs import take_cards as task
    else:
        from guandan.training import self_play as task

        level = parse_level(cfg["environment"]["level"])
        if (
            resume
            and (path / "config.yaml").exists()
            and level != parse_level(resume["config"]["environment"]["level"])
        ):
            raise ValueError("change the level in a new experiment directory")
    path.mkdir(parents=True, exist_ok=bool(resume))
    if resume and not (path / "config.yaml").exists():
        (path / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    hp = cfg["training"]
    models = tuple(m.to(backend) for m in task.build(cfg))
    opts = [
        torch.optim.Adam(m.parameters(), lr=hp[k + "_lr"])
        for k, m in zip(("actor", "critic"), models)
    ]
    state = dict(iteration=0, samples=0, games=0, visits=[0] * 7, pool=[], config=cfg)
    if resume:
        state = resume
        for m, o, weights, opt in zip(
            models, opts, state["models"], state["optimizers"]
        ):
            m.load_state_dict(weights)
            o.load_state_dict(opt)
        if not (path / "initial.pt").exists():
            atomic(
                path / "initial.pt",
                dict(
                    actor=models[0].state_dict(),
                    config=state["config"],
                    encoding=encoding(state["config"]),
                    samples=state["samples"],
                    by_level=state.get("by_level", {}),
                ),
            )
        if cfg["game"] == "guandan" and "by_level" not in state:
            # Older checkpoints always trained on a single fixed level.
            previous = parse_level(state["config"]["environment"]["level"])
            if previous != "all":
                state["by_level"] = {
                    str(previous): dict(games=state["games"], samples=state["samples"])
                }
        state["config"] = cfg
    else:
        (path / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        state["initial"] = task.evaluate(models)
        atomic(
            path / "initial.pt",
            dict(actor=models[0].state_dict(), config=cfg, encoding=encoding(cfg)),
        )
        # Match rollout randomness across critic ablations despite different parameter counts.
        if cfg["game"] != "take":
            torch.manual_seed(cfg["seed"])
    metadata = dict(
        agent_versions={"random": "uniform-v1", "rule": "length-v1"},
        available=dict(
            mps=torch.backends.mps.is_available(), cuda=torch.cuda.is_available()
        ),
        start=datetime.now().isoformat(),
        git=git("rev-parse", "--verify", "HEAD") or None,
        dirty=bool(git("status", "--porcelain")),
        device=backend,
        platform=platform.platform(),
        python=platform.python_version(),
        seed=cfg["seed"],
        deps={p: version(p) for p in ["torch", "numpy", "PyYAML", "tensorboard"]},
        parameters=[sum(p.numel() for p in m.parameters()) for m in models],
        rules="take-v1" if cfg["game"] == "take" else "gd-single-A",
        encoding=encoding(cfg),
        resumed_at=state["iteration"],
        target_samples=target_samples,
    )
    if resume and (path / "metadata.json").is_file():
        original = json.loads((path / "metadata.json").read_text())
        metadata["start"] = original["start"]
    writer = SummaryWriter(str(path / "tb"))
    if resume:
        restore(state["rng"], backend)
    dump(path / "metadata.json", metadata)
    for _ in range(rounds or cfg["rounds"]):
        if algorithm == "dmc":
            lr, models[0].epsilon = dmc.rates(hp, state["samples"])
        else:
            lr = actor_rate(hp, state["samples"])
        for group in opts[0].param_groups:
            group["lr"] = lr
        tick = time.perf_counter
        t0 = tick()
        rows, replay, game = task.collect(
            cfg, models, state["iteration"], state["games"], state["pool"]
        )
        t1 = tick()
        if algorithm == "dmc":
            dmc.targets(rows)
        else:
            advantages(rows, hp["gamma"], hp["gae_lambda"], hp["normalize_advantage"])
        t2 = tick()
        if algorithm == "dmc":
            metrics, traces = dmc.update(rows, models, opts, hp), []
            status = (
                f"Q_MSE={metrics['q_loss']:.5f} lr={metrics['actor_lr']:.7f} "
                f"epsilon={metrics['epsilon']:.4f}"
            )
        else:
            metrics, traces = update(rows, models, opts, hp)
            status = f"KL={metrics['kl']:.5f} lr={metrics['actor_lr']:.7f}"
        t3 = tick()
        state["iteration"] += 1
        state["samples"] += len(rows)
        state["games"] += game["games"]
        i, samples = state["iteration"], state["samples"]
        speed = dict(
            rollout_s=t1 - t0,
            update_s=t3 - t2,
            total_s=t3 - t0,
            decisions_s=len(rows) / (t3 - t0),
            games_s=game["games"] / (t3 - t0),
            max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        speed["returns_s" if algorithm == "dmc" else "gae_s"] = t2 - t1
        if backend == "mps":
            speed.update(
                mps_bytes=torch.mps.current_allocated_memory(),
                driver_bytes=torch.mps.driver_allocated_memory(),
            )
        if "self_play" in cfg:
            game["mode"] = "self_play"
        else:
            game["mode"] = "fixed"
        result = dict(
            iteration=i,
            samples=samples,
            new=len(rows),
            performance=speed,
            rollout=game,
        )
        result[algorithm] = metrics
        if algorithm == "ppo":
            result["value"] = diagnostics(rows)
        dump(path / "metrics.jsonl", result, True)
        dump(path / "replay.jsonl", dict(iteration=i, **replay), True)
        for trace in traces:
            dump(path / "samples.jsonl", dict(iteration=i, **trace), True)
        log_scalars(writer, result, i)
        writer.flush()
        if "visits" in game:
            state["visits"] = [x + y for x, y in zip(state["visits"], game["visits"])]
        else:
            for rank, counts in game["by_level"].items():
                seen = state.setdefault("by_level", {}).setdefault(
                    rank, dict(games=0, samples=0)
                )
                for field in ("games", "samples"):
                    seen[field] += counts[field]
            metadata["by_level"] = state["by_level"]
            task.snapshot(cfg, path, models[0], state, len(rows))
        state.update(
            models=[m.state_dict() for m in models],
            optimizers=[o.state_dict() for o in opts],
            rng=rng_state(backend),
            path=str(path.resolve()),
        )
        atomic(path / "checkpoint.pt", state)
        metadata.update(
            last_save=datetime.now().isoformat(), pool=state["pool"], samples=samples
        )
        dump(path / "metadata.json", metadata)
        print(
            f"{path} round={i} samples={samples} speed={speed['decisions_s']:.0f}/s "
            f"{status} reward={game['reward']:.4f}",
            flush=True,
        )
        if target_samples is not None and samples >= target_samples:
            break
    writer.close()
    atomic(
        path / "actor.pt",
        dict(
            actor=models[0].state_dict(),
            config=cfg,
            encoding=encoding(cfg),
            samples=state["samples"],
            by_level=state.get("by_level", {}),
        ),
    )
    if cfg["game"] == "take":
        after = task.evaluate(models)
        dump(
            path / "evaluation.json",
            dict(initial=state["initial"], final=after, visits=state["visits"]),
        )
        report(path, state["initial"], after, state["visits"])
    else:
        task.finish(path, cfg, state)
    metadata["finished"] = datetime.now().isoformat()
    dump(path / "metadata.json", metadata)
    return state


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", type=Path)
    src.add_argument("--resume", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--rounds", type=int)
    p.add_argument(
        "--level", type=parse_level, help="all or a fixed level, e.g. 2, J, A"
    )
    p.add_argument("--evaluation-games", type=int, help="Number of games per matchup")
    p.add_argument(
        "--target-samples",
        type=int,
        help="Stop after the round reaching this cumulative decision count",
    )
    args = p.parse_args()
    saved = (
        torch.load(args.resume, map_location="cpu", weights_only=False)
        if args.resume
        else None
    )
    cfg = (
        deepcopy(saved["config"]) if saved else yaml.safe_load(args.config.read_text())
    )
    path = args.out or (
        args.resume.parent
        if saved
        else Path("experiments") / datetime.now().strftime("EXP-%Y%m%d-%H%M%S-%f")
    )
    if args.rounds is not None and args.rounds < 1:
        p.error("rounds must be positive")
    if args.level is not None or args.evaluation_games is not None:
        if cfg["game"] != "guandan":
            p.error("level and match evaluation are for Guandan")
        if saved and path.resolve() == args.resume.parent.resolve():
            p.error("use --out with a new directory to override a saved configuration")
        if args.level is not None:
            cfg["environment"]["level"] = args.level
        if args.evaluation_games is not None:
            if args.evaluation_games < 2 or args.evaluation_games % 2:
                p.error("evaluation-games must be positive and even")
            cfg["evaluation_games"] = args.evaluation_games
    if (
        saved
        and args.out
        and args.out.exists()
        and args.out.resolve() != args.resume.parent.resolve()
    ):
        p.error("resume into the source experiment or a new directory")
    cfg["rounds"] = args.rounds or (1 if saved else cfg["rounds"])
    train(cfg, path, saved, target_samples=args.target_samples)


if __name__ == "__main__":
    main()
