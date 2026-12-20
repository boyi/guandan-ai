"""Convert a player's visible board to the same legal choices and inputs as training."""

import re
from collections import Counter
from pathlib import Path

import torch

from guandan._engine import actions
from guandan.envs.guandan_env import parse
from guandan.evaluate import load_actor
from guandan.models.cards import actor_row

RANKS = ["", "", *"23456789", "10", *"JQKA"]
SUITS = "CDHS"
KINDS = [
    "过牌",
    "单张",
    "对子",
    "三张",
    "三带对",
    "顺子",
    "三连对",
    "三同连张",
    "炸弹",
    "同花顺",
    "四王",
]
SEATS = ("我", "下家", "队友", "上家")
MODELS = {"dmc": "DMC-001", "mappo": "SCALE-001"}
ALL_LEVEL_MODELS = {"dmc": "DMC-ALL-001", "mappo": "MAPPO-ALL-001"}
PASS = "0:0::"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(data, allowed):
    require(isinstance(data, dict), "请输入 JSON 对象")
    unknown = set(data) - set(allowed.split())
    require(not unknown, "无法识别的字段 " + ", ".join(sorted(unknown))[:80])


def rank(value):
    name = str(value).upper()
    require(name in RANKS[2:], "点数请用 2 到 10、J、Q、K 或 A")
    return RANKS.index(name)


def seat(name):
    if type(name) is int and 0 <= name <= 3:
        return name
    require(isinstance(name, str), "缺少出牌人 player")
    for i, names in enumerate(
        [
            ("self", "我", "自己"),
            ("right", "右", "下家"),
            ("partner", "队友", "对家", "上"),
            ("left", "左", "上家"),
        ]
    ):
        if name.lower() in names:
            return i
    raise ValueError("player 应为 self、right、partner 或 left")


def card_id(text):
    require(isinstance(text, str), "每张牌都要写明点数和花色")
    name = text.upper().replace("\ufe0f", "")
    if name in ("小王", "BJ"):
        return 52
    if name in ("大王", "RJ"):
        return 53
    for suit, symbol, chinese in zip(SUITS, "♣♦♥♠", ["梅花", "方块", "红桃", "黑桃"]):
        name = name.replace(symbol, suit).replace(chinese, suit)
    name = name.replace("红心", "H").replace("方片", "D")
    if len(name) >= 2 and name[0] in SUITS:
        name = name[1:] + name[0]
    if len(name) >= 2 and name[-1] in SUITS and name[:-1] in RANKS[2:]:
        return (rank(name[:-1]) - 2) * 4 + SUITS.index(name[-1])
    raise ValueError(f"无法识别牌 {text[:20]}，请用 AS、10H、BJ 或 RJ 等格式")


def code(card):
    if card >= 52:
        return ("BJ", "RJ")[card - 52]
    return RANKS[card // 4 + 2] + SUITS[card % 4]


def cards(raw, maximum=27):
    if isinstance(raw, str):
        raw = [s for s in re.split(r"[\s,，、]+", raw) if s]
    require(
        isinstance(raw, list) and len(raw) <= maximum,
        f"请提供不超过 {maximum} 张的牌列表",
    )
    result = [card_id(s) for s in raw]
    counts(result)
    return result


def counts(ids):
    frequencies = Counter(ids)
    for c, n in frequencies.items():
        require(n <= 2, f"{code(c)} 出现了 {n} 次，两副牌最多有两张，请重新识别")
    return [frequencies[i] for i in range(54)]


def target(key):
    return (list(parse(key)[2]), key) if key else None


def describe(key):
    kind, power, ids, wild = parse(key)
    return dict(
        action="pass" if kind == 0 else "play",
        cards=[code(c) for c in ids],
        kind=KINDS[kind],
        wild=[RANKS[r] for r in wild],
        power=power,
        action_id=key,
    )


def declaration(event, level, previous=None):
    fields(event, "player cards kind wild")
    ids = cards(event.get("cards"), 10)
    require(ids, "跟牌目标不可为空，领出请用 top=null")
    keys = [
        a for a in actions(ids, level, target(previous)) if len(parse(a)[2]) == len(ids)
    ]
    if "kind" in event:
        keys = [a for a in keys if KINDS[parse(a)[0]] == event["kind"]]
    if "wild" in event:
        require(isinstance(event["wild"], list), "wild 应为配牌替代的点数列表")
        wild = tuple(sorted(rank(v) for v in event["wild"]))
        keys = [a for a in keys if parse(a)[3] == wild]
    require(keys, "无法组成所声明的合法牌型，请核对级牌、花色、配牌和跟牌目标")
    if len(keys) > 1:
        options = [
            f"{KINDS[parse(a)[0]]} 配 {','.join(describe(a)['wild'])}" for a in keys
        ]
        raise ValueError(
            "配牌声明不唯一，请补充 kind 和 wild，可选 " + " / ".join(options[:14])
        )
    return keys[0]


def public_event(raw):
    if isinstance(raw, str):
        parts = re.split(r"\s*[:：]\s*|\s+", raw.strip(), maxsplit=1)
        require(len(parts) == 2, "请按“上家:8S 8D”或“队友:过”的格式记录每一手")
        player, text = parts
        raw = {"player": player, "cards": text}
    fields(raw, "player cards kind wild")
    if raw.get("cards") in ("过", "过牌", "pass", "PASS"):
        raw = dict(raw, cards=[])
    return raw


def history_state(events, level):
    """Follow public actions from the deal, including passes, exits and partner leads."""
    require(
        isinstance(events, list) and len(events) < 432,
        "history 应为从开局起的完整出牌数组",
    )
    remaining = [27] * 4
    top = None
    owner = turn = seat(public_event(events[0]).get("player")) if events else 0
    played = []
    history = []
    pending = 0
    for i, raw in enumerate(events, 1):
        event = public_event(raw)
        require(
            seat(event.get("player")) == turn,
            f"第 {i} 手出牌顺序不符，应轮到 {SEATS[turn]}",
        )
        if event.get("cards") == []:
            require(
                top is not None
                and not event.get("wild")
                and event.get("kind", "过牌") == "过牌",
                f"第 {i} 手不能过牌",
            )
            key = PASS
            pending -= 1
        else:
            try:
                key = declaration(event, level, top)
            except ValueError as exc:
                raise ValueError(f"第 {i} 手，{exc}") from exc
            top = key
            owner = turn
            played.extend(parse(key)[2])
            remaining[turn] -= len(parse(key)[2])
            require(remaining[turn] >= 0, f"第 {i} 手超出剩牌数")
            require(not finished(remaining), "对局已结束，不再出牌")
            pending = sum(n > 0 and j != turn for j, n in enumerate(remaining))
        history.append(dict(player=turn, action_id=key, left=remaining.copy()))
        if pending == 0:
            turn = owner if remaining[owner] else (owner + 2) % 4
            top = None
        else:
            turn = (turn + 1) % 4
            while not remaining[turn]:
                turn = (turn + 1) % 4
    require(turn == 0, f"现在轮到 {SEATS[turn]}，请核对历史并等到自己回合")
    return remaining, played, top, owner, history


def finished(left):
    return (left[0] == left[2] == 0) or (left[1] == left[3] == 0)


def prepare(data):
    fields(data, "level hand remaining top played history model")
    level = rank(data.get("level"))
    hand = cards(data.get("hand"))
    require(hand, "请填写自己的完整手牌")
    mode = data.get("model", "auto")
    require(mode in ("auto", "dmc", "mappo"), "模型请选择 auto、dmc 或 mappo")
    warnings = []
    left = data.get("remaining")
    if "remaining" in data:
        require(
            isinstance(left, list)
            and len(left) == 4
            and all(type(x) is int and 0 <= x <= 27 for x in left),
            "remaining 请按自己、右侧下家、对家、左侧上家填写 4 个 0 到 27 的整数",
        )
    top = None
    owner = 0
    if data.get("top") is not None:
        top = declaration(data["top"], level)
        owner = seat(data["top"].get("player"))
        require(owner != 0, "跟牌目标应来自其他座位，重新领出请使用 top=null")
    if "history" in data:
        known, played, current, holder, history = history_state(data["history"], level)
        require(left is None or left == known, "剩牌数与完整历史不一致")
        require(
            "top" not in data or (current == top and (not top or holder == owner)),
            "跟牌目标与完整历史不一致",
        )
        require(
            "played" not in data
            or sorted(cards(data["played"], 108)) == sorted(played),
            "已出牌与完整历史不一致",
        )
        left, top, owner = known, current, holder
        complete = True
    else:
        require(
            left is not None and "top" in data,
            "需要 remaining 和 top，领出请明确填写 top=null",
        )
        history = []
        table = list(parse(top)[2]) if top else []
        require(left[owner] + len(table) <= 27, "目标玩家的剩牌数与出牌张数矛盾")
        played = cards(data["played"], 108) if "played" in data else table
        require(not (Counter(table) - Counter(played)), "已出牌必须包含当前跟牌目标")
        total = sum(left) + len(played)
        require(
            total == 108 if "played" in data else total <= 108,
            "已出牌和四家剩牌应合计 108 张",
        )
        if total < 108:
            warnings.append("未提供完整已出牌，只使用当前桌面可见的牌估计。")
        complete = sum(left) == 108
    require(
        left[0] == len(hand),
        f"按当前记录，我应剩 {left[0]} 张，hand 中有 {len(hand)} 张，请核对",
    )
    require(not finished(left), "对局已结束，不再出牌")
    counts(hand + played)
    if mode == "auto":
        mode = "mappo" if complete else "dmc"
    require(
        mode != "mappo" or complete,
        "MAPPO 需要完整出牌历史，请补充 history 或使用 auto",
    )
    legal = actions(hand, level, target(top))
    obs = dict(
        hand=counts(hand),
        played=counts(played),
        remaining=left,
        top=top,
        owner=owner,
        level=level,
        lead=top is None,
    )
    return actor_row(obs, 0, legal, history), hand, mode, warnings


def positions(hand, key):
    indices = []
    for c in parse(key)[2]:
        indices.append(
            next(i for i, x in enumerate(hand, 1) if x == c and i not in indices)
        )
    return sorted(indices)


class Advisor:
    def __init__(self, root=Path("experiments")):
        self.models = {}
        self.versions = {}
        self.two_models = {}
        self.two_versions = {}
        for name, legacy in MODELS.items():
            version = ALL_LEVEL_MODELS[name]
            fixed = root / legacy / "actor.pt"
            if not (root / version / "actor.pt").is_file():
                version = legacy
            actor = load_actor(root / version / "actor.pt")
            self.models[name] = actor
            self.versions[name] = version
            # Keep the level-2 specialist when both checkpoints are installed.
            if version != legacy and fixed.is_file():
                self.two_models[name] = load_actor(fixed)
                self.two_versions[name] = legacy
            else:
                self.two_models[name] = actor
                self.two_versions[name] = version

    @torch.inference_mode()
    def recommend(self, data):
        row, hand, mode, warnings = prepare(data)
        level = rank(data["level"])
        actor = (self.two_models if level == 2 else self.models)[mode]
        version = (self.two_versions if level == 2 else self.versions)[mode]
        if level not in actor.trained_levels:
            warnings.append(f"当前模型未记录打 {RANKS[level]} 的训练样本，请谨慎使用。")
        scores, mask = actor([row])
        scores = scores.masked_fill(~mask, -torch.inf)
        if mode == "mappo":
            scores = scores.softmax(-1)
        legal = row["legal_actions"]
        values = scores[0, : len(legal)].tolist()
        best = sorted(range(len(legal)), key=values.__getitem__, reverse=True)[:5]
        options = [dict(**describe(legal[i]), score=values[i]) for i in best]
        key = options[0]["action_id"]
        return dict(
            ok=True,
            model=mode,
            version=version,
            level=RANKS[level],
            hand=[code(c) for c in hand],
            **options[0],
            positions=positions(hand, key),
            legal_count=len(legal),
            score_type="q" if mode == "dmc" else "probability",
            alternatives=options[1:],
            warnings=warnings,
        )
