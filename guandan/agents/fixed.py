from guandan.envs.guandan_env import parse


def choose(name, actions, rng):
    if name == "random":
        return rng.randrange(len(actions))
    if name != "rule":
        raise ValueError(name)

    def cost(i):
        k, power, cards, wild = parse(actions[i])
        # Prefer long ordinary plays, then passing, then expensive bombs.
        return (
            2 if k >= 8 else 1 if k == 0 else 0,
            -len(cards),
            power,
            len(wild),
            actions[i],
        )

    return min(range(len(actions)), key=cost)
