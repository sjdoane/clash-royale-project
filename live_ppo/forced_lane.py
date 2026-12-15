"""--forced-lane: where a --leak-floor forced play may be placed (live_ppo/driver.py; default OFF).

The leak floor (--leak-floor, v3 checkpoints) forces the WHEN coin to "play" at a full bar; which
card and which tile are still the net's own draws. In the 2026-11-27 afternoon session
(runs/live/20261127-115232; runs/live_1127pm/AUDIT.md E17 and E29) forced plays went into the lane
away from the threat. With --forced-lane, and only on a decision the leak floor forced:

  threat   an enemy unit on our half or in the river: a non-zero cell of the observation's
           enemy unit-count channel (ClashRoyaleEnv.CH_COUNT + 1) on a row whose centre is below
           the river's far edge (geometry river_y_end 17.5, so rows 0-17). Enemy towers stand on
           rows 26-31 and are never threats. Flying and ground units count alike.
  lane     each threat belongs to the lane of its column (x < ARENA_CENTER_X 8.5 is the left
           lane). The lane chosen is the one holding the threat nearest (straight line, tiles)
           to that lane's own Princess Tower position (3, 6) or (14, 6); a tie goes left.
           Whether that tower still stands is not read.
  region   with a threat: that lane's half of the width (left x 0-8, right x 9-17) on rows
           0-17. With no threat: "behind the King", rows below the King's centre row
           (y < 2.5, rows 0-2) within KING_HALF_SPAN columns of the centre (x 5-12).
  apply    the driver ANDs the region with the actuator's tappable rows and, for the card the
           net drew, with that card's own legal cells (the live loop's third mask, pocket cells
           included). The net's placement logits are then sampled over what is left, so the
           distribution inside the region is the net's own, renormalised. If nothing is left
           for the drawn card, the card keeps its unrestricted cells ("fallback" in the log).

No new policy logic: the WHEN coin, the card and the logits are the net's. The option only
removes cells. Geometry comes from the engine bindings (perception/geometry.load_geometry,
ARENA_CENTER_X, CH_COUNT); nothing here holds a second copy of an engine constant except
KING_HALF_SPAN, which is this option's own choice.

Pure numpy, no engine import at module level, so tests build a Layout by hand.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: 2026-11-27 coordinator: False = with no threat the forced play is NOT restricted (driver keeps the
#: policy's own placement); True = the original behaviour (behind the King).
RESTRICT_NO_THREAT = False

#: columns either side of the King's centre that count as "behind the King" (x 5-12 with the
#: centre at 8.5). The gen2_l engine opens row 0 at x 6-11 and rows 1-2 at x 5-6 / 11-12 to every
#: troop and spell of the 2.6 deck, and rows 1-2 at x 5 / 12 to the Cannon. On the iPhone geometry
#: all 612 cells are tappable (live.log of 20261127-115232); where row 0 is not, rows 1-2 remain.
KING_HALF_SPAN = 3.5


@dataclass(frozen=True)
class Layout:
    width: int
    height: int
    center_x: float
    river_y_end: float
    king: tuple[float, float]
    princess_left: tuple[float, float]
    princess_right: tuple[float, float]
    enemy_count_channel: int


def layout_from_engine() -> Layout:
    """The Layout of the engine already imported in this process (call after the driver's
    engine import, so the same binary answers)."""
    import clash_royale_env as E  # noqa: PLC0415
    import geometry as G  # noqa: PLC0415  (perception/geometry.py)

    g = G.load_geometry()
    return Layout(width=int(g.width), height=int(g.height), center_x=float(E.ARENA_CENTER_X),
                  river_y_end=float(g.river_y_end), king=tuple(g.own_king),
                  princess_left=tuple(g.own_princess_left), princess_right=tuple(g.own_princess_right),
                  enemy_count_channel=int(E.ClashRoyaleEnv.CH_COUNT) + 1)


def threats(obs, lay: Layout) -> list[tuple[int, int]]:
    """(x, y) cells holding an enemy unit on our half or in the river."""
    plane = lay.width * lay.height
    c = lay.enemy_count_channel
    ch = np.asarray(obs[c * plane:(c + 1) * plane], dtype=np.float32).reshape(lay.height, lay.width)
    ys, xs = np.nonzero(ch > 0)
    return [(int(x), int(y)) for x, y in zip(xs, ys) if y < lay.river_y_end]


def choose(obs, lay: Layout):
    """(lane, threat, distance): lane "L" / "R" for the side of the threat nearest its lane's
    Princess Tower, "K" (behind the King) with no threat; threat (x, y) or None."""
    best = None
    for x, y in threats(obs, lay):
        left = x < lay.center_x
        tx, ty = lay.princess_left if left else lay.princess_right
        key = (math.hypot(x - tx, y - ty), 0 if left else 1)
        if best is None or key < best[0]:
            best = (key, "L" if left else "R", (x, y))
    if best is None:
        return "K", None, None
    return best[1], best[2], round(best[0][0], 2)


def region(lane: str, lay: Layout) -> np.ndarray:
    """Flat bool mask (height * width, cell = y * width + x) of the cells a forced play may use."""
    ys, xs = np.mgrid[0:lay.height, 0:lay.width]
    if lane == "K":
        m = (ys < lay.king[1]) & (np.abs(xs - lay.center_x) <= KING_HALF_SPAN)
    elif lane in ("L", "R"):
        m = ((xs < lay.center_x) if lane == "L" else (xs > lay.center_x)) & (ys < lay.river_y_end)
    else:
        raise ValueError(f"lane {lane!r}")
    return m.reshape(-1)


def restrict(legal, reg):
    """legal & reg if that leaves a cell, else legal. Returns (mask, fell_back). Works on numpy
    arrays and torch bool tensors of the same shape."""
    m = legal & reg
    if bool(m.any()):
        return m, False
    return legal, True
