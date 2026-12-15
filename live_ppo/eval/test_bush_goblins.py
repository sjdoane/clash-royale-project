"""Tests for live_ppo/bush_goblins.py: naming the goblins a Suspicious Bush releases."""
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "live_ppo"))

import bush_goblins as BG  # noqa: E402


def bush(tid, t, tile, born=0.0, side=1):
    return {"track": tid, "cls": BG.BUSH, "side": side, "tile_f": tile, "age": t - born, "held": 0.0,
            "born_tile": tile}


def gob(tid, t, tile, born, cls="goblin", side=1):
    return {"track": tid, "cls": cls, "side": side, "tile_f": tile, "age": t - born, "held": 0.0,
            "born_tile": tile}


def frames(lo, hi, dt=0.1):
    n = int(round((hi - lo) / dt))
    return [round(lo + i * dt, 3) for i in range(n + 1)]


def run(rule, script):
    """Run `rule` over script(t), which returns the dets at time t; return ({t: marked set}, log events)."""
    got, log = {}, []
    for t in frames(0.0, 6.0):
        got[t] = rule.update(script(t), t)
        log += rule.log
    return got, log


def test_pop_marks_the_goblins_born_there():
    rule = BG.BushPops()

    def s(t):
        d = []
        if t <= 2.0:
            d.append(bush(1, t, (3.0, 9.0)))
        if 2.1 <= t <= 4.0:
            d += [gob(2, t, (3.5, 9.5), born=2.1), gob(3, t, (2.4, 9.0), born=2.1, cls="spear-goblin")]
        return d
    got, log = run(rule, s)
    assert all(not got[t] for t in got if t < 2.25)
    assert got[2.3] == {2, 3} and got[4.0] == {2, 3}
    assert got[4.1] == set()                      # the tracks are gone
    pops = [e for e in log if e["ev"] == "pop"]
    assert len(pops) == 1 and pops[0]["bush"] == 1 and pops[0]["t"] == 2.0


def test_marks_capped_closest_in_time_first():
    rule = BG.BushPops()
    borns = {10: 2.0, 11: 2.1, 12: 1.5, 13: 2.2, 14: 0.9, 15: 0.7}

    def s(t):
        d = [bush(1, t, (3.0, 9.0))] if t <= 2.0 else []
        d += [gob(k, t, (3.0, 9.5), born=b) for k, b in borns.items() if b <= t <= 5.0]
        return d
    got, _ = run(rule, s)
    # all six are on screen when the pop is declared; the cap keeps the 4 that started closest to the pop
    assert got[3.5] == {10, 11, 12, 13}


def test_far_own_side_old_and_young_are_not_marked():
    rule = BG.BushPops()

    def s(t):
        d = [bush(1, t, (3.0, 9.0))] if t <= 2.0 else []
        if 0.2 <= t <= 1.0:                      # a young bush (0.8 s old when it goes)
            d.append(bush(5, t, (14.0, 9.0), born=0.2))
        if 2.1 <= t <= 4.0:
            d += [gob(20, t, (8.0, 9.0), born=2.1),               # 5 tiles away
                  gob(21, t, (3.0, 9.5), born=2.1, side=0),       # ours
                  gob(22, t, (3.0, 9.5), born=0.4)]               # started 1.6 s before the pop
        if 1.4 <= t <= 2.5:
            d.append(gob(23, t, (14.0, 9.0), born=1.4))          # near the young bush only
        return d
    got, log = run(rule, s)
    assert all(not v for v in got.values())
    assert [e["bush"] for e in log if e["ev"] == "pop"] == [1]   # bush 5 never reached MIN_AGE_S


def test_young_bush_at_threshold():
    rule = BG.BushPops(min_age_s=1.0)
    for t in frames(0.0, 0.9):
        rule.update([bush(1, t, (3.0, 9.0))], t)
    for t in frames(1.0, 2.0):
        rule.update([], t)
        assert not [e for e in rule.log if e["ev"] == "pop"]


def test_flicker_cancels_and_withdraws_marks():
    rule = BG.BushPops()

    def s(t):
        d = []
        if t <= 2.0 or 2.4 <= t <= 4.0:         # the bush blinks out for 0.3 s, then walks on
            d.append(bush(1, t, (3.0, 9.0 - 0.1 * max(0.0, t - 2.0))))
        if 2.1 <= t <= 5.0:
            d.append(gob(2, t, (3.4, 9.0), born=2.1))            # a goblin box on the bush
        return d
    got, log = run(rule, s)
    assert got[2.3] == {2}                        # provisional mark
    assert got[2.4] == set() and got[3.0] == set()
    c = [e for e in log if e["ev"] == "cancel"]
    assert c and c[0]["why"] == "same track" and c[0]["unmarked"] == [2]


def test_new_bush_id_nearby_cancels():
    rule = BG.BushPops()

    def s(t):
        d = []
        if t <= 2.0:
            d.append(bush(1, t, (3.0, 9.0)))
        if 2.3 <= t <= 4.0:
            d.append(bush(9, t, (3.2, 8.5), born=2.3))          # the tracker re-ids the walking bush
        if 2.1 <= t <= 4.0:
            d.append(gob(2, t, (3.0, 9.3), born=2.1))
        return d
    got, log = run(rule, s)
    assert got[2.6] == set() and got[3.5] == set()
    c = [e for e in log if e["ev"] == "cancel" and e["bush"] == 1]
    assert c and c[0]["why"] == "another bush track"


def test_far_bush_does_not_cancel():
    rule = BG.BushPops()

    def s(t):
        d = []
        if t <= 2.0:
            d.append(bush(1, t, (3.0, 9.0)))
        if 2.3 <= t <= 4.0:
            d.append(bush(9, t, (14.0, 9.0), born=2.3))         # the other lane
        if 2.1 <= t <= 4.0:
            d.append(gob(2, t, (3.0, 9.3), born=2.1))
        return d
    got, log = run(rule, s)
    assert got[3.5] == {2}
    assert not [e for e in log if e["ev"] == "cancel" and e["bush"] == 1]


def test_track_that_turns_goblin_starts_then():
    rule = BG.BushPops()

    def s(t):
        d = [bush(1, t, (3.0, 9.0))] if t <= 2.0 else []
        if 0.2 <= t <= 1.0:
            d.append({**gob(30, t, (3.0, 9.4), born=0.2), "cls": "knight"})   # old track, other class
        if 1.1 <= t <= 4.0:
            d.append(gob(30, t, (3.0, 9.4), born=0.2))         # same id, now a goblin box at 1.1
        return d
    got, log = run(rule, s)
    m = [e for e in log if e["ev"] == "mark"]
    assert got[2.3] == {30} and m and abs(m[0]["dt"] - (1.1 - 2.0)) < 1e-6


def test_reset_forgets_everything():
    rule = BG.BushPops()
    for t in frames(0.0, 2.0):
        rule.update([bush(1, t, (3.0, 9.0))], t)
    for t in frames(2.1, 2.4):
        rule.update([gob(2, t, (3.0, 9.4), born=2.1)], t)
    assert rule.marked == {2}
    rule.reset()
    assert (rule.bush, rule.gob, rule.pops, rule.marked, rule.log, rule.bush_hist) == ({}, {}, [], set(), [], [])
    assert rule.update([gob(2, 2.5, (3.0, 9.4), born=2.1)], 2.5) == set()


def test_untracked_dets_are_ignored():
    rule = BG.BushPops()
    assert rule.update([{"cls": "goblin", "side": 1, "tile_f": (3, 9)}], 0.0) == set()
    assert rule.update(None, 0.1) == set()


@dataclass(frozen=True)
class U:
    card_sim_id: int
    unit_name: str


@dataclass(frozen=True)
class GS:
    units: tuple


def test_remap_only_bush_goblins_with_goblin_ids():
    gs = GS((U(4, "goblin"), U(23, "spear-goblin"), U(4, BG.NAME), U(23, BG.NAME), U(85, BG.NAME)))
    out = BG.remap(gs)
    assert [u.card_sim_id for u in out.units] == [4, 23, BG.ROW_ID, BG.ROW_ID, 85]
    assert out.units[0] is gs.units[0] and out.units[4] is gs.units[4]


def test_remap_identity_without_bush_goblins():
    gs = GS((U(4, "goblin"), U(85, "suspicious-bush")))
    assert BG.remap(gs) is gs
