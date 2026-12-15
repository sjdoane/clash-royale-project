"""Observation rows for the bodies a card leaves behind, measured from the engine.

The live encoder looks a unit's observation row up by `UnitObservation.card_sim_id`,
and the stock table (`perception_encoder.card_table()`) has one row per card,
measured on the card's first body. A body that appears later (a death spawn, a
curse, a rebirth) or the second body type of a two-body card has no row, so it
would be dropped or drawn with its parent's row (Golemite as a Golem). Training
shows each of these bodies with its own HP, type, DPS, range and speed.

  PROXY        detector class -> a real card id, for classes with no card of their
               own. Only the unit path reads it; proxies keep the tracker's unit
               kind (troop / flyer / building) right.
  ROW_ID       detector class -> a synthetic card id (>= 1000) whose row is the
               body's. `remap(gs)` swaps the ids just before encoding, so
               perception logs keep real card ids.
  install(PE)  measures every ROW_ID body and adds the rows to PE.card_table().

`measure` injects the parent card for team 1 five rows in front of our left
Princess Tower (at 1 HP for a death spawn, so the first arrow kills it) and reads
the engine's team-0 observation on the first tick the body is alone in its cell at
spawn HP. `validate()` runs the same procedure on stock cards and must reproduce
their stock rows exactly. Driver option: `--body-rows off|rows|on|on-confirmed`.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

# Detector class -> real card id for the unit path, where the driver's
# yolo_card_id gives None today. Real ids only: UNIT_KIND / _is_building call
# engine.get_card_info on them.
PROXY = {
    "elixir-golem-big": 90,          # Elixir Golem (its stock row is the big body's)
    "elixir-golem-mid": 90,
    "goblin-brawler": 4,             # a ground troop; Goblin Cage (97) is a building
    "phoenix-big": 59,               # Phoenix (its stock row is the big body's)
    "barbarian-barrel-hero": 8,      # Barbarians: a ground melee troop
}

# Detector class -> (synthetic row id, parent card injected, engine body id, recipe).
# recipe "death": parent at 1 HP; "full": parent at full HP; "curse": Mother Witch
# with two of our Skeletons to curse.
BODIES = {
    "golemite":              (1001, 19, -1, "death"),    # Golem -> Golemite
    "lava-pup":              (1002, 91, -29, "death"),   # Lava Hound -> Lava Pups
    "elixir-golem-mid":      (1003, 90, -32, "death"),   # Elixir Golem -> Elixir Golemite
    "elixir-golem-small":    (1004, 90, -33, "death"),   # ... -> Elixir Blob
    "goblin-brawler":        (1005, 97, -31, "death"),   # Goblin Cage -> Goblin Brawler
    "hog":                   (1006, 68, -34, "curse"),   # Mother Witch -> Cursed Hog
    "rascal-boy":            (1007, 113, 113, "full"),   # the Boy alone
    "rascal-girl":           (1008, 113, -28, "full"),   # a Girl alone
    "phoenix-small":         (1009, 59, -19, "death"),   # Phoenix -> reborn Phoenix
    "barbarian-barrel-hero": (1010, 174, -47, "full"),   # Hero Barbarian Barrel's Barbarian
}
# The sim has no Phoenix egg: the reborn Phoenix (-19) appears the tick the Phoenix
# dies, where the real game leaves an egg for about 4 s. Showing the egg as the
# reborn Phoenix is what the training observation shows at that moment.
SAME_ROW = {"phoenix-egg": "phoenix-small"}

ROW_ID = {cls: v[0] for cls, v in BODIES.items()}
ROW_ID.update({cls: ROW_ID[src] for cls, src in SAME_ROW.items()})

# The id the driver gives each class before remap (PROXY or today's yolo_card_id),
# so remap only touches a unit that came through the expected path.
EXPECTED_CID = {
    "golemite": 19, "lava-pup": 91, "elixir-golem-mid": 90, "elixir-golem-small": 90,
    "goblin-brawler": 4, "hog": 68, "rascal-boy": 113, "rascal-girl": 113,
    "phoenix-small": 59, "phoenix-egg": 59, "barbarian-barrel-hero": 8,
}

CELL = (3.5, 10.5)
MAX_TICKS = 900


def _opp_channels(PE):
    return {"count": PE.CH_COUNT + 1, "fly": PE.CH_FLYING + 1, "aa": PE.CH_ANTIAIR + 1,
            "dps": PE.CH_DPS + 1, "rng": PE.CH_RANGE + 1, "spd": PE.CH_SPEED + 1}


def _env(PE, parent, recipe):
    env = PE._E(PE._PROBE_DECK, PE._PROBE_DECK)
    env.reset()
    x, y = CELL
    if recipe == "curse":
        for dx in (-1.0, 1.0):
            env.inject(24, x + dx, y - 3.0, 0)        # our Skeletons, to be cursed
    if recipe == "death":
        env.inject(parent, x, y, 1, hp=1.0)
    else:
        env.inject(parent, x, y, 1)
    return env


def measure(PE, parent, body_id, recipe="full", name=None):
    """CardAttributes of engine body `body_id` (spawned through card `parent`) as the
    team-0 observation shows it on its first clean tick."""
    P, W, H = PE.PLANE, PE.BOARD_WIDTH, PE.BOARD_HEIGHT
    base = PE.base_spatial()
    opp = _opp_channels(PE)
    env = _env(PE, parent, recipe)
    if not hasattr(env, "get_units"):
        raise RuntimeError("body_rows needs an engine with get_units "
                           "(the current engine build): run with CR_ENGINE set, or --body-rows off")
    spawn_hp = {}
    for _ in range(MAX_TICKS):
        env.step_self_play(PE.HAND_SIZE, 0.0, 0.0, PE.HAND_SIZE, 0.0, 0.0, 1)
        units = [u for u in env.get_units() if u["team"] == 1 and not u["tower"]]
        for u in units:
            spawn_hp.setdefault(u["id"], u["hp"])
        obs = np.asarray(env.get_observation_for_team(0), np.float32)
        for u in units:
            if u["card_id"] != body_id or u["hp"] < spawn_hp[u["id"]] or not u["targetable"]:
                continue
            x, y = int(u["x"]), int(u["y"])
            if not (0 <= x < W and 0 <= y < H):
                continue
            if any(v is not u and (int(v["x"]), int(v["y"])) == (x, y) for v in units):
                continue
            c = y * W + x
            if any(base[ch * P + c] != 0.0 for ch in (4, 5, 6, 7, *opp.values())):
                continue                               # a tower's cell
            hp = [obs[(4 + k) * P + c] for k in range(4)]        # float32, as the stock probe
            lit = [k for k in range(4) if hp[k] > 0.0]
            if len(lit) != 1 or obs[opp["count"] * P + c] <= 0.0:
                continue                               # the engine does not show it
            k = lit[0]
            # a saturated plane (HP above MAX_TROOP_HP, Golem) gives max_hp = the divisor,
            # exactly as the stock table does; no body measured here is that large (tested)
            v = {key: float(obs[ch * P + c]) for key, ch in opp.items()}
            assert abs(v["count"] * PE.MAX_CELL_UNITS - 1.0) < 1e-4, (body_id, v["count"])
            return PE.CardAttributes(
                card_id=-1, name=name or u["name"], type_offset=k,
                max_hp=float(hp[k] * PE.MAX_TROOP_HP), units=1,
                flying=v["fly"], antiair=v["aa"], dps=v["dps"],
                attack_range=v["rng"], speed=v["spd"], is_building=False)
    raise RuntimeError(f"body {body_id} of card {parent}: no clean tick in {MAX_TICKS}")


def rows(PE):
    """Synthetic row id -> measured CardAttributes, for every ROW_ID class."""
    out = {}
    for cls, (rid, parent, body, recipe) in BODIES.items():
        a = measure(PE, parent, body, recipe, name=f"{cls} (body {body} of card {parent})")
        out[rid] = replace(a, card_id=rid)
    return out


def validate(PE, card_id):
    """measure() on a stock card's own body reproduces its stock row (all but the
    body count, which is per placement in the stock row and 1 per box here)."""
    stock = PE.card_table()[card_id]
    mine = replace(measure(PE, card_id, card_id, "full"), card_id=card_id,
                   name=stock.name, units=stock.units, is_building=stock.is_building)
    return mine == stock, stock, mine


def install(PE, table=None):
    """Add the body rows to PE.card_table() (or `table`); returns what was added."""
    table = PE.card_table() if table is None else table
    added = {}
    for rid, a in rows(PE).items():
        if rid in table:
            continue
        table[rid] = a
        added[rid] = a
    return added


def remap(gs):
    """gs with each ROW_ID class's units pointed at its body row. Units of every
    other class are the same objects; with nothing to change, gs itself."""
    changed = False
    units = []
    for u in gs.units:
        rid = ROW_ID.get(u.unit_name)
        if rid is not None and u.card_sim_id == EXPECTED_CID.get(u.unit_name):
            u = replace(u, card_sim_id=rid)
            changed = True
        units.append(u)
    return replace(gs, units=tuple(units)) if changed else gs


# Variant "on-confirmed": "on" without goblin-brawler, whose boxes are often wrong,
# and a PROXY box reaches the tracker only once confirmed. A wrong proxy box is
# almost always a lone box with no box of the same card and side nearby in the
# frames before it, and one such box can re-shuffle the tracker's matching. A
# confirmed body enters one frame later than in "on".
PROXY_CONFIRMED = {k: v for k, v in PROXY.items() if k != "goblin-brawler"}
CONFIRM_FRAMES = 3
CONFIRM_TILES = 1.5
CONFIRM_MAX_S = 1.0             # history older than this (a pause, a new match) does not confirm


class ProxyConfirm:
    """Gate PROXY boxes on confirmation.

    drop(dets, t) returns the id() of each PROXY box with no box of the same proxy card
    and side within CONFIRM_TILES on one of the last CONFIRM_FRAMES calls (each at most
    CONFIRM_MAX_S old). Every box of the frame goes into the history.
    """

    def __init__(self, proxy=None, frames=CONFIRM_FRAMES, tiles=CONFIRM_TILES, max_s=CONFIRM_MAX_S):
        self.proxy = PROXY_CONFIRMED if proxy is None else proxy
        self.frames, self.tiles, self.max_s = frames, tiles, max_s
        self.hist: list[tuple] = []     # (t, [(card, side, x, y)])

    def reset(self):
        self.hist = []

    def drop(self, dets, t: float) -> set:
        cur = [(self.proxy[d["cls"]], int(d["side"]), float(d["tile"][0]), float(d["tile"][1]))
               for d in dets or () if d["cls"] in self.proxy]
        prev = [b for tt, bs in self.hist if t - tt <= self.max_s for b in bs]
        out = set()
        for d in dets or ():
            if d["cls"] not in self.proxy:
                continue
            c, s = self.proxy[d["cls"]], int(d["side"])
            x, y = float(d["tile"][0]), float(d["tile"][1])
            if not any(c == c2 and s == s2 and np.hypot(x - x2, y - y2) <= self.tiles
                       for c2, s2, x2, y2 in prev):
                out.add(id(d))
        self.hist = (self.hist + [(t, cur)])[-self.frames:]
        return out
