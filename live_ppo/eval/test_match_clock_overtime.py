"""Tests that hud_live.MatchClock does not latch a false overtime from partial timer reads.

When an overlay hides one timer glyph, a two-digit read such as "07" (of 2:07) used to be
taken as 7 s left; a later "02" confirmed it, and the next true 2:01 looked like the jump
into overtime. The clock now accepts only strict three-digit reads (STRICT_READ) and expires
a pending first reading after PEND_GAP_S.

M9 is a recorded sequence of glyph strings around such a misread. It is fed to the clock
directly; without the two rules it must reproduce the false latch. A true overtime must
still latch.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
_ENG = Path(os.environ.get("CR_ENGINE") or (REPO / "engine"))
for p in (REPO / "live_ppo", REPO / "video_dataset" / "detector", _ENG / "python_ai", _ENG / "perception", _ENG):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
pytest.importorskip("clash_royale_env")
import hud_live as H  # noqa: E402


# (first frame, last frame, wall t first, wall t last, glyph string); frames in a row are spread
# evenly between the two times.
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
    """The lenient rule of hud.read_timer: two or three digits as [M]SS, so "07" is 7 s; else None."""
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
    """Feed the readings; return (frame of the first overtime latch or None, {frame: (left, ot, elapsed)})."""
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


def test_fixed_clock_does_not_latch_overtime_on_m9():
    latch, out = run(H.MatchClock(), new_value)
    assert latch is None
    left, ot, el = out[16448]
    assert (left, ot) == (121, False) and el == pytest.approx(59.0, abs=0.01)
    left, ot, el = out[16480]
    assert (left, ot) == (118, False) and 61.5 < el < 63.0
    # partial reads never move the clock off the countdown (the first frame is still pending)
    assert out[16378][0] is None
    assert all(v[0] >= 118 for f, v in out.items() if f > 16378)


def test_old_behaviour_reproduces_the_false_latch():
    latch, out = run(OldClock(), old_value)
    assert latch == 16448
    assert out[16440][0] == 2 and out[16448][:2] == (121, True)
    assert out[16448][2] == pytest.approx(180.0, abs=0.01)


def test_each_half_of_the_fix_alone_stops_this_latch():
    """Strict reads alone and the pending expiry alone (with the lenient reader) each prevent the false latch."""
    class StrictOnly(H.MatchClock):
        PEND_GAP_S = None

    class ExpiryOnly(H.MatchClock):
        STRICT_READ = False

    assert run(StrictOnly(), new_value)[0] is None
    assert run(ExpiryOnly(), old_value)[0] is None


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
