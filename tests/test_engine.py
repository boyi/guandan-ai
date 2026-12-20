from collections import Counter
from itertools import combinations, combinations_with_replacement
import random

import pytest

from guandan._engine import actions
from guandan.envs.guandan_env import GuandanEnv, parse


def reference(hand, level):
    """Brute force physical subsets and declarations, independent of rank templates."""
    wc = (level - 2) * 4 + 2

    def rank(c):
        return c // 4 + 2 if c < 52 else c - 37

    def power(r):
        return (15 if r == level else r) if r < 15 else r + 1

    for n in range(1, len(hand) + 1):
        for cards in set(combinations(sorted(hand), n)):
            if n == 1:
                yield 1, power(rank(cards[0])), cards, ()
                continue
            if cards == (52, 52, 53, 53):
                yield 10, 18, cards, ()
            normal = [c for c in cards if c != wc]
            for w in combinations_with_replacement(range(2, 15), cards.count(wc)):
                counts = Counter([rank(c) for c in normal] + list(w))
                if len(counts) == 1:
                    yield {2: 2, 3: 3}.get(n, 8), power(next(iter(counts))), cards, w
                if sorted(counts.values()) == [2, 3]:
                    yield 4, power(counts.most_common()[0][0]), cards, w
                if max(counts) > 14 or len(set(counts.values())) != 1:
                    continue
                k = {(5, 5): 5, (6, 3): 6, (6, 2): 7}.get((n, len(counts)))
                if not k:
                    continue
                ranks = sorted(counts)
                if ranks[-1] - ranks[0] != len(ranks) - 1:
                    if ranks != [*range(2, len(ranks) + 1), 14]:
                        continue
                    ranks = [1] + ranks[:-1]
                if k == 5 and len({c % 4 for c in normal}) == 1:
                    yield 9, ranks[-1], cards, w
                    if not w:
                        continue
                yield k, ranks[-1], cards, w


def test_exhaustive():
    rng = random.Random(42)
    for hand in [
        [2, 2, 0, 1, 4, 4, 5, 8],
        [48, 0, 4, 8, 12, 16, 52, 52],
        [2, 2, 4, 4, 52, 52, 53, 53],
        [32, 36, 40, 44, 48, 0, 4],
        [2, 2, 4, 4, 5, 5, 6, 6, 7, 7],
    ] + [rng.sample(range(54), 8) for _ in range(35)]:
        ids = actions(hand, 2)
        assert len(set(ids)) == len(ids)
        assert set(map(parse, ids)) == set(reference(hand, 2))


def test_replay():
    g = GuandanEnv()
    g.reset(123)
    assert "hands" not in g.get_observation(0)
    with pytest.raises(ValueError):
        g.step("0:0::")
    rng = random.Random(7)
    path = []
    while not g.is_terminal():
        legal = g.get_legal_actions()
        action = rng.choice(legal)
        path.append((legal, action))
        g.step(action)
    assert sum(g.get_rewards()) == pytest.approx(0)
    result = g.get_global_state()
    g.reset(123)
    for legal, action in path:
        assert legal == g.get_legal_actions()
        g.step(action)
    assert result == g.get_global_state()
