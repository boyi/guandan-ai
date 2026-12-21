import random


from guandan.training.checkpoint import atomic, encoding


def select(cfg, pool):
    if "self_play" not in cfg:
        return cfg["opponent"]
    spec = cfg["self_play"]
    names = ["current_policy", "recent_opponent", "historical_opponent", "rule_agent"]
    weights = [spec[k + "_ratio"] for k in names]
    if min(weights) < 0 or abs(sum(weights) - 1) > 1e-6:
        raise ValueError("invalid opponent mixture")
    recent = pool[-4:]
    early = pool[:-4]
    choice = random.choices(["current", recent, early, "rule"], weights)[0]
    if isinstance(choice, list):
        return random.choice(choice)["path"] if choice else "current"
    return choice


def snapshot(cfg, path, actor, state, new):
    if "self_play" not in cfg:
        return
    interval = cfg["self_play"]["checkpoint_interval_samples"]
    n = state["samples"]
    if n // interval > (n - new) // interval:
        dest = (path / f"v{state['iteration']}.pt").resolve()
        atomic(
            dest,
            dict(
                actor=actor.state_dict(),
                config=cfg,
                encoding=encoding(cfg),
                samples=n,
                by_level=state.get("by_level", {}),
            ),
        )
        state["pool"].append(
            dict(path=str(dest), samples=n, version=state["iteration"])
        )
