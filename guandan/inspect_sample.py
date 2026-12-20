import argparse
import json
import math
from pathlib import Path

import yaml


def read(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def verify(trace, cfg):
    s = trace["sample"]

    def check(actual, expected):
        if not math.isclose(actual, expected, abs_tol=2e-5, rel_tol=2e-5):
            raise ValueError((actual, expected))

    delta = s["reward"] + cfg["gamma"] * s["next_old_value"] - s["old_value"]
    check(s["td_error"], delta)
    check(s["raw_advantage"], delta + cfg["gamma"] * cfg["gae_lambda"] * s["next_gae"])
    check(s["value_target"], s["raw_advantage"] + s["old_value"])
    if "advantage_scale" in s:
        check(
            s["normalized_advantage"],
            (s["raw_advantage"] - s["advantage_mean"]) / s["advantage_scale"],
        )
    check(
        s["advantage"],
        s["normalized_advantage"] if cfg["normalize_advantage"] else s["raw_advantage"],
    )
    check(s["old_log_prob"], trace["snapshots"]["start"]["log_prob"])
    check(s["old_value"], trace["snapshots"]["start"]["value"])
    if s["legal_actions"][s["action_index"]] != s["action_id"]:
        raise ValueError("wrong action index")
    if "batch" in trace:
        for k in ("actor_loss", "critic_loss"):
            check(
                trace["batch"]["sample_" + k],
                trace["snapshots"]["before"][k] / trace["batch"]["size"],
            )
    for snap in trace["snapshots"].values():
        acts = snap["actions"]
        if set(acts) != set(s["legal_actions"]):
            raise ValueError("mismatched candidates")
        peak = max(a["logit"] for a in acts.values())
        logz = peak + math.log(sum(math.exp(a["logit"] - peak) for a in acts.values()))
        entropy = 0.0
        for a in acts.values():
            logp = a["logit"] - logz
            check(a["probability"], math.exp(logp))
            entropy -= math.exp(logp) * logp
        logp = acts[s["action_id"]]["logit"] - logz
        ratio = math.exp(logp - s["old_log_prob"])
        eps = cfg["clip_epsilon"]
        bound = min(max(ratio, 1 - eps), 1 + eps)
        raw, clip = ratio * s["advantage"], bound * s["advantage"]
        for k, value in dict(
            log_prob=logp,
            ratio=ratio,
            bounded_ratio=bound,
            raw=raw,
            clipped=clip,
            actor_loss=-min(raw, clip) - cfg["entropy_coef"] * entropy,
            entropy=entropy,
            critic_loss=(snap["value"] - s["value_target"]) ** 2,
        ).items():
            check(snap[k], value)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", type=Path, required=True)
    for k, default in dict(game=1, player=0, step=1, iteration=None).items():
        p.add_argument("--" + k, type=int, default=default)
    a = p.parse_args()
    root = a.experiment if a.experiment.is_dir() else Path("experiments") / a.experiment
    trace = next(
        (
            t
            for t in read(root / "samples.jsonl")
            if (a.iteration is None or a.iteration == t["iteration"])
            and all(
                t["sample"][k] == v
                for k, v in dict(
                    game_id=a.game, player_id=a.player, step=a.step
                ).items()
            )
        ),
        None,
    )
    if not trace:
        p.error("此决策未保存，查看 replay.jsonl 与 samples.jsonl 中的局号和座位")
    s = trace["sample"]
    game = next(r for r in read(root / "replay.jsonl") if r["game_id"] == a.game)
    cfg = yaml.safe_load((root / "config.yaml").read_text())["training"]
    verify(trace, cfg)
    if game["game"] == "guandan":
        from guandan.compare import reconstruct

        reconstruct(game, s["history_end"], s)
    if game["game"] == "guandan":
        from guandan.envs.guandan_env import parse

        hand = [card for card, n in enumerate(s["observation"][:54]) for _ in range(n)]
        print(f"手牌 ID {hand}，所选声明与实牌 {parse(s['action_id'])}")
    print(
        json.dumps(
            dict(history=game["history"][: s["history_end"]], training=cfg, **trace),
            ensure_ascii=False,
            indent=2,
        )
    )
    print(
        "复算通过。批次整体更新共享参数，单条样本的截断不能阻止其他样本改变它的概率。"
    )


if __name__ == "__main__":
    main()
