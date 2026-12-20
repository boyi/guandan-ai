import json
from functools import lru_cache

from guandan._engine import Batch


@lru_cache(maxsize=65536)
def parse(action_id):
    kind, power, cards, wild = action_id.split(":")

    def numbers(s):
        return tuple(map(int, s.split(","))) if s else ()

    return int(kind), int(power), numbers(cards), numbers(wild)


def relative(values, seat):
    return values[seat:] + values[:seat]


def observe(view, seat):
    return dict(
        hand=view["hands"][seat].copy(),
        played=view["played"].copy(),
        top=view["top"],
        remaining=relative(view["left"], seat),
        level=view["level"],
        owner=(view["owner"] - seat) % 4,
        turn=(view["turn"] - seat) % 4,
        lead=view["top"] is None,
    )


class GuandanEnv:
    def reset(self, seed=123, level=2, first=0):
        self.engine = Batch([seed], level, [first], 1)
        self.view = json.loads(self.engine.views())[0]
        self.history = []
        return self.get_observation(first)

    def current_player(self):
        return None if self.is_terminal() else self.view["turn"]

    def get_observation(self, player_id):
        return observe(self.view, player_id)

    def get_global_state(self):
        return json.loads(json.dumps(self.view))

    def get_legal_actions(self):
        return self.view["legal"].copy()

    def step(self, action):
        index = self.view["legal"].index(action)
        seat = self.current_player()
        self.engine.step([index])
        self.view = json.loads(self.engine.views())[0]
        self.history.append(dict(player=seat, action_id=action, left=self.view["left"]))
        return self.is_terminal()

    def is_terminal(self):
        return self.view["done"]

    def get_rewards(self):
        return self.view["rewards"].copy()

    def get_result(self):
        return self.view["order"].copy()
