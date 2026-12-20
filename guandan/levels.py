"""Rank schedule for single deals, independent of table and rollout boundaries."""

RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")


def parse_level(value):
    name = str(value).upper()
    if name == "ALL":
        return "all"
    if name in RANKS:
        return RANKS.index(name) + 2
    if name in ("11", "12", "13", "14"):
        return int(name)
    raise ValueError("level must be all, 2..14, J, Q, K or A")


def label(value):
    level = parse_level(value)
    return "2 到 A" if level == "all" else RANKS[level - 2]


def schedule(value, indices):
    """Use a zero-based global game index, or the pair index in matches.

    13 is coprime with the four first seats and eight seat/team assignments.
    Each rank therefore sees every assignment over 104 consecutive games.
    """
    level = parse_level(value)
    return [2 + i % 13 if level == "all" else level for i in indices]
