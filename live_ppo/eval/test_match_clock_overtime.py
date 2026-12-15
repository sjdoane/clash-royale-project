"""hud_live.MatchClock: no false overtime from partial timer reads (live fix 2026-11-27).

    .venv/bin/python -m pytest -q live_ppo/eval/test_match_clock_overtime.py

Live 20261127-115232 m9 (runs/live_1127pm/LIVE_FIXES.md): at 2:07 left an overlay hid one timer
glyph. The old reader took the two-digit "07" as 7 s left, then read nothing for 5 s (one glyph
only), then "02" (of 2:02) as 2 s, which "confirmed" the pending 7, so 2 s left was accepted. The
true 2:01 that followed matched the overtime jump (<= 10 s left -> <= 2:00) and the clock latched
overtime at f16448, from 59 s to the end of the match: x2 elixir in the estimator, an afforded
Cannon the game refused, and 0.0 elixir in view at f16896-f16906 while the HUD showed 2.

Part 1 (always runs, no recordings): the m9 readings f16378-f16480, as the glyph strings the
recorder's frames gave (runs/live_1127pm/clock_replay/reads/20261127-115232.jsonl), fed to the
clock with feed(). The fixed clock must not latch; the old behaviour (PEND_GAP_S None, STRICT_READ
False, the old reader's values) must reproduce the false latch, and so must the backup
live_ppo/hud_live.py.bak_pre_livefix1127 when present.
Part 2: the strict reader's rules on glyph strings, and a true overtime (0:01 -> 2:00 with the
badge) still latching.
Part 3 (skipped without the replay cache): the m9 readings of the whole match from the cache.
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
_ENG = Path(os.environ.get("CR_ENGINE") or (REPO / "build" / "gen2_l" / "engine"))
if not (_ENG / "python_ai").is_dir():
    _ENG = REPO / "engine"
for p in (REPO / "live_ppo", REPO / "video_dataset" / "detector", _ENG / "python_ai", _ENG / "perception", _ENG):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
pytest.importorskip("clash_royale_env")
import hud_live as H  # noqa: E402

BACKUP = REPO / "live_ppo" / "hud_live.py.bak_pre_livefix1127"
CACHE = REPO / "runs" / "live_1127pm" / "clock_replay" / "reads" / "20261127-115232.jsonl"

# m9, f16378-f16480: (first frame, last frame, wall t first, wall t last, glyph string). Frames in a
# run are spread evenly between the two times (the recorder runs at ~10.7 Hz here).
M9 = [
    (16378, 16388, 1478.30, 1479.21, "208"),
    (16389, 16389, 1479.30, 1479.30, "207"),
    (16390, 16390, 1479.39, 1479.39, "07"),
    (16391, 16395, 1479.48, 1479.85, "7"),
    (16396, 16399, 1479.94, 1480.22, "07"),
    (16400, 16408, 1480.32, 1481.16, "6"),
    (16409, 16418, 1481.26, 1482.19, "5"),
    (16419, 16427, 1482.30, 1483.16, "4"),
    (16428, 16438, 1483.26, 1484.23, "3"),
    (16439, 16447, 1484.33, 1485.19, "02"),
    (16448, 16456, 1485.30, 1486.17, "201"),
    (16457, 16466, 1486.27, 1487.24, "200"),
    (16467, 16475, 1487.35, 1488.23, "159"),
    (16476, 16480, 1488.34, 1488.79, "158"),
]


def old_value(s):
    """hud.read_timer's value for a glyph string (video_dataset/detector/hud.py; the same rule as
    clock_replay.old_value): two or three digits as [M]SS, so "07" is 7 s; else no reading."""
    d = s.replace(":", "")
    if not d.isdigit() or not 2 <= len(d) <= 3:
        return None
    return int(d[:-2] or 0) * 60 + int(d[-2:])


def new_value(s):
    """read_timer_strict's rule: exactly three digits, seconds 00-59."""
    d = s.replace(":", "")
    if len(d) != 3 or not d.isdigit() or int(d[1:]) > 59:
        return None
    return int(d[0]) * 60 + int(d[1:])


def frames(seq=M9):
    for f0, f1, t0, t1, s in seq:
        n = f1 - f0 + 1
        for i in range(n):
            yield f0 + i, t0 + (t1 - t0) * (i / (n - 1) if n > 1 else 0.0), s


def run(clk, value, seq=M9):
    """Feed the readings; -> (frame of the first overtime latch or None, {frame: (left, ot, elapsed)})."""
    latch, out = None, {}
    for f, t, s in frames(seq):
        el = clk.feed(value(s), False, 1, t)
        if clk.overtime and latch is None:
            latch = f
        out[f] = (clk.last_left, clk.overtime, el)
    return latch, out


class OldClock(H.MatchClock):
    PEND_GAP_S = None
    STRICT_READ = False


# ---------------------------------------------------------------- part 1: the m9 fixture

def test_fixture_values_match_the_cached_readers():
    """The fixture's old/new values are what the replay cache recorded for those frames."""
    if not CACHE.exists():
        pytest.skip(f"replay cache missing: {CACHE}")
    want = {f: s for f, _t, s in frames()}
    seen = 0
    for line in open(CACHE):
        r = json.loads(line)
        if r["frame"] in want and "s" in r:
            assert r["s"] == want[r["frame"]], r["frame"]
            assert r["old"] == old_value(r["s"]) and r["new"] == new_value(r["s"]), r
            seen += 1
    assert seen == len(want)


def test_fixed_clock_does_not_latch_overtime_on_m9():
    latch, out = run(H.MatchClock(), new_value)
    assert latch is None
    left, ot, el = out[16448]
    assert (left, ot) == (121, False) and el == pytest.approx(59.0, abs=0.01)
    left, ot, el = out[16480]
    assert (left, ot) == (118, False) and 61.5 < el < 63.0
    # the partial reads never moved the clock off the countdown (the first frame is the fresh
    # clock's pending first reading)
    assert out[16378][0] is None
    assert all(v[0] >= 118 for f, v in out.items() if f > 16378)


def test_old_behaviour_reproduces_the_false_latch():
    latch, out = run(OldClock(), old_value)
    assert latch == 16448
    assert out[16440][0] == 2 and out[16448][:2] == (121, True)
    assert out[16448][2] == pytest.approx(180.0, abs=0.01)


def test_backup_module_reproduces_the_false_latch():
    if not BACKUP.exists():
        pytest.skip(f"backup missing: {BACKUP}")
    spec = importlib.util.spec_from_loader(
        "hud_live_before_t", importlib.machinery.SourceFileLoader("hud_live_before_t", str(BACKUP)))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hud_live_before_t"] = mod
    spec.loader.exec_module(mod)
    clk = mod.MatchClock()

    class Stub:
        left = None

        def read_timer(self, _img):
            return self.left, 1.0

        def read_phase(self, _img):
            return False, 1

    clk.hud = st = Stub()
    latch = None
    for f, t, s in frames():
        st.left = old_value(s)
        clk.update(None, t)
        if clk.overtime and latch is None:
            latch = f
    assert latch == 16448


def test_each_half_of_the_fix_alone_stops_this_latch():
    """Strict reads alone and the pending expiry alone (with the old reader) each prevent it."""
    class StrictOnly(H.MatchClock):
        PEND_GAP_S = None

    class ExpiryOnly(H.MatchClock):
        STRICT_READ = False

    assert run(StrictOnly(), new_value)[0] is None
    assert run(ExpiryOnly(), old_value)[0] is None


# ---------------------------------------------------------------- part 2: rules

@pytest.mark.parametrize("s,want", [("201", 121), ("200", 120), ("059", 59), ("000", 0), ("07", None),
                                    ("7", None), ("02", None), ("2:01", 121), ("260", None), ("1201", None),
                                    ("", None)])
def test_strict_value_rule(s, want):
    assert new_value(s) == want


def test_strict_reader_on_glyph_strings(monkeypatch):
    """read_timer_strict itself, with the glyph pass stubbed to return the given labels."""
    class Tm:
        def __init__(self, labs):
            self.labs = iter(labs)

        def classify(self, _g):
            return next(self.labs), 1.0, None

    class Hud:
        TIMER_ROI = (0, 0, 1, 1)

        def __init__(self, labs):
            self.labs = labs

        def glyphs(self, _crop, _a, _b):
            return [(0, 0, 0, 0, None)] * len(self.labs)

        def _tmpl(self, _name):
            return Tm(self.labs)

    import numpy as np
    img = np.zeros((4, 4, 3), np.uint8)
    assert H.read_timer_strict(img, Hud(list("2:01"))) == 121
    assert H.read_timer_strict(img, Hud(list("07"))) is None
    assert H.read_timer_strict(img, Hud(list("2x01"))) == 121       # "x" = unknown glyph, skipped
    assert H.read_timer_strict(img, Hud(list("261"))) is None
    assert H.read_timer_strict(img, Hud([])) is None


def test_true_overtime_still_latches():
    """Regulation runs out (0:03 .. 0:01), then the countdown shows 2:00 with the x2 badge."""
    seq = [(1, 10, 0.0, 0.9, "003"), (11, 20, 1.0, 1.9, "002"), (21, 30, 2.0, 2.9, "001"),
           (31, 40, 3.0, 3.9, "200"), (41, 50, 4.0, 4.9, "159")]
    clk = H.MatchClock()
    latch, out = run(clk, new_value, seq)
    assert latch == 31
    assert clk.ot_start == 120 and out[50][0] == 119
    assert out[50][2] == pytest.approx(clk.regulation + 1, abs=0.01)


def test_overtime_label_latches_without_a_jump():
    clk = H.MatchClock()
    for i, t in enumerate((0.0, 0.1, 0.2)):
        clk.feed(100, i == 2, 2, t)
    assert clk.overtime and clk.ot_start == 100


def test_pending_expires_after_the_gap():
    """A first reading followed by nothing for > PEND_GAP_S is not confirmed by the next one."""
    clk = H.MatchClock()
    clk.feed(150, False, 1, 0.0)
    clk.feed(None, False, 1, 1.0)
    clk.feed(147, False, 1, 3.0 + H.MatchClock.PEND_GAP_S)     # consistent with 150 but too late
    assert clk.last_left is None
    clk.feed(147, False, 1, 3.1 + H.MatchClock.PEND_GAP_S)
    assert clk.last_left == 147


# ---------------------------------------------------------------- part 3: the whole of m9

def test_whole_m9_from_cache():
    if not CACHE.exists():
        pytest.skip(f"replay cache missing: {CACHE}")
    rows = [json.loads(line) for line in open(CACHE)]
    rows = [r for r in rows if r.get("match") == 9 and r.get("in_game")]
    clk_new, clk_old = H.MatchClock(), OldClock()
    latch_new = latch_old = None
    for r in rows:
        lab, mult = (r["label"], r["badge"]) if "s" in r else (False, clk_new.mult_badge)
        clk_new.feed(r.get("new"), lab, mult, r["t"])
        clk_old.feed(r.get("old"), lab, mult, r["t"])
        if clk_new.overtime and latch_new is None:
            latch_new = (r["frame"], clk_new.last_left, mult)
        if clk_old.overtime and latch_old is None:
            latch_old = (r["frame"], clk_old.last_left, mult)
    assert latch_old == (16448, 121, 1)
    # the fixed clock latches the true overtime, with the x2 badge on screen
    assert latch_new is not None and latch_new[0] > 17000 and latch_new[1] == 120 and latch_new[2] == 2
