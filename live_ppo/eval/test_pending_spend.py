"""Tests for live_ppo/pending_spend.PendingSpend and the driver's --pending-spend hooks.

The HUD's drop animation flashes the elixir digit to 0 for one frame, after which the old
value shows again for 0.2-0.4 s. A play must stay owed until the drop is read twice, so a
second card is not sent on elixir already spent. M7 and M4 are recorded boards of this case.

The driver tests read live_ppo/driver.py's source to check the flag is the only way in.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "live_ppo"))
import pending_spend as PSM  # noqa: E402
from pending_spend import PendingSpend  # noqa: E402

DRIVER = REPO / "live_ppo" / "driver.py"
R = PSM.RATE_1X
G13 = 13.0 / 28.0          # --afford-project's lead at 1x (elixir)


def card(i, t, cost, label="card", failed=False):
    return (("card", i), t, cost, label, failed)


def feed(ps, rows, spends_at, mult=1.0):
    """Return the owed on each board; rows are (t, digit, est), spends_at(t) the spends known then."""
    return [ps.board(t, d, e, mult, spends_at(t)) for t, d, e in rows]


def allowed(cost, e, mult=1.0):
    p = min(e + G13 * mult, 10.0) if e > 0 else 0.0
    return 0 < cost <= p + 1e-6


# Recorded boards: (capture time after the first play's issue, HUD digit, elixir estimate).
# M7: Fireball (4) issued at 0.0; The Log (2) decided on the 0.494 board.
M7 = [(-0.318, 4, 4.768), (-0.219, 4, 4.803), (-0.121, 4, 4.839), (-0.011, 4, 4.878), (0.092, 4, 4.915),
      (0.195, 4, 4.951), (0.298, 0, 0.007), (0.396, 4, 4.042), (0.494, 4, 4.077), (0.603, 1, 1.116),
      (0.710, 1, 1.154), (0.813, 1, 1.191), (0.913, 1, 1.227), (1.020, 1, 1.265)]
# M4: Musketeer (4) issued at 0.0; Cannon (3) decided on the 0.491 board.
M4 = [(-0.315, 5, 5.556), (-0.214, 5, 5.592), (-0.110, 5, 5.629), (-0.008, 5, 5.666), (0.098, 5, 5.703),
      (0.197, 5, 5.739), (0.297, 0, 0.774), (0.394, 4, 4.809), (0.491, 4, 4.844), (0.590, 1, 1.879),
      (0.688, 1, 1.914), (0.789, 1, 1.950), (0.891, 2, 2.000)]


@pytest.mark.parametrize("credit", ["model", "full"])
@pytest.mark.parametrize("case", ["m7", "m4"])
def test_live_flash_cases(case, credit):
    rows, first, second, dec_t = ((M7, 4, 2, 0.494) if case == "m7" else (M4, 4, 3, 0.491))
    ps = PendingSpend(credit=credit)
    owed = {}
    for t, d, e in rows:
        sp = [card(0, 0.0, first, "first")] if t > 0.0 else []
        owed[t] = (ps.board(t, d, e, 1.0, sp), e)
    o, e = owed[dec_t]
    view = max(0.0, e - o)
    assert o > 2.9, "the first play's cost must still be owed on the decision board"
    assert not allowed(second, view), f"{case}: the second card must not be offered (view {view:.2f})"
    # the one-frame 0 flash does not clear it; two readings of the drop do
    s = ps.spends[("card", 0)]
    assert s.state == "dropped"
    assert 0.6 < s.t_end < 0.75
    # after the drop nothing is owed: no double count
    t_last, _d, e_last = rows[-1]
    assert owed[t_last][0] == 0.0
    if credit == "model":
        # the view equals the elixir before the play, less its cost, plus regeneration
        ref_e = [e for t, _d, e in rows if t <= 0.0][-1]
        ref_t = [t for t, _d, _e in rows if t <= 0.0][-1]
        assert view == pytest.approx(ref_e - first + R * (dec_t - ref_t), abs=0.01)


def test_flash_alone_never_clears():
    ps = PendingSpend()
    sp = [card(0, 0.0, 4)]
    ps.board(-0.05, 5, 5.5, 1.0, [])
    for i, d in enumerate([5, 5, 0, 5, 5, 5, 0, 5, 5]):
        o = ps.board(0.1 * (i + 1), d, d + 0.5, 1.0, sp)
        assert ps.spends[("card", 0)].state == "pending"
        if d != 0:
            assert o > 3.5          # owed in full while the old value shows
    assert ps.spends[("card", 0)].n_drop == 0


@pytest.mark.parametrize("credit", ["model", "full"])
def test_partial_drop_then_full(credit):
    """For a 4-cost play from 5, a reading of 4 is not the drop (a fall of 3 is needed); 1 is."""
    ps = PendingSpend(credit=credit)
    sp = [card(0, 0.0, 4)]
    ps.board(-0.05, 5, 5.2, 1.0, [])
    o4 = ps.board(0.10, 4, 4.2, 1.0, sp)
    assert ps.spends[("card", 0)].state == "pending"
    if credit == "full":
        assert o4 == 4.0
    else:
        # 5.2 - 4 + regen ~ 1.25: 4.2 - 1.25 = 2.95 owed, the partial drop is not taken twice
        assert o4 == pytest.approx(4.2 - (5.2 - 4 + R * 0.15), abs=1e-6)
    ps.board(0.20, 1, 1.25, 1.0, sp)
    ps.board(0.30, 1, 1.28, 1.0, sp)
    assert ps.spends[("card", 0)].state == "dropped"
    assert ps.owed() == 0.0


def test_regeneration_is_not_taken_for_the_drop():
    """A digit rise from regeneration before the HUD shows the play keeps it owed; the drop clears it once."""
    ps = PendingSpend(credit="full")
    sp = [card(0, 0.0, 3)]
    ps.board(-0.05, 3, 3.9, 1.0, [])
    assert ps.board(0.10, 4, 4.0, 1.0, sp) == 3.0
    assert ps.board(0.20, 4, 4.05, 1.0, sp) == 3.0
    assert ps.board(0.30, 1, 1.05, 1.0, sp) == 0.0      # first reading of the drop: the estimate has it
    assert ps.board(0.40, 1, 1.08, 1.0, sp) == 0.0
    assert ps.spends[("card", 0)].state == "dropped"
    # later boards: nothing taken again while the digit regenerates
    for k in range(5):
        assert ps.board(0.5 + 0.3 * k, 1 + k // 3, 1.1 + 0.1 * k, 1.0, sp) == 0.0


def test_drop_needed_counts_regeneration():
    """The drop is judged against the bar plus regeneration since the issue, not the reading at the issue."""
    ps = PendingSpend(credit="full")
    sp = [card(0, 0.0, 4)]
    ps.board(-0.05, 4, 4.95, 2.0, [])
    for t in (0.5, 1.0, 1.5, 2.0):
        ps.board(t, 6 if t < 2.0 else 4, 6.0, 2.0, sp)
    assert ps.spends[("card", 0)].state == "pending"
    ps.board(2.1, 4, 4.4, 2.0, sp)
    assert ps.spends[("card", 0)].state == "pending"
    ps.board(2.2, 3, 3.1, 2.0, sp)
    ps.board(2.3, 3, 3.2, 2.0, sp)
    assert ps.spends[("card", 0)].state == "dropped"


def test_stacked_plays():
    """Two plays 0.5 s apart, neither shown: both owed; the HUD shows the first, then the second."""
    ps = PendingSpend(credit="full")
    a, b = card(0, 0.0, 4, "A"), card(1, 0.5, 2, "B")
    ps.board(-0.05, 8, 8.5, 1.0, [])
    assert ps.board(0.2, 8, 8.55, 1.0, [a]) == 4.0
    assert ps.board(0.45, 8, 8.6, 1.0, [a]) == 4.0
    assert ps.board(0.6, 8, 8.65, 1.0, [a, b]) == 6.0
    ps.board(0.7, 4, 4.7, 1.0, [a, b])
    assert ps.board(0.8, 4, 4.75, 1.0, [a, b]) == 2.0         # A shown twice: only B owed
    assert ps.spends[("card", 0)].state == "dropped"
    # B's drop is judged after A's drop is taken off 'without': a 4 is not B's drop
    assert ps.spends[("card", 1)].state == "pending"
    ps.board(0.9, 2, 2.8, 1.0, [a, b])
    ps.board(1.0, 2, 2.85, 1.0, [a, b])
    assert ps.spends[("card", 1)].state == "dropped"
    assert ps.owed() == 0.0


def test_stacked_model_credit_is_never_more_than_full():
    for credit in ("model", "full"):
        ps = PendingSpend(credit=credit)
        a, b = card(0, 0.0, 4), card(1, 0.3, 3)
        ps.board(-0.05, 9, 9.4, 1.0, [])
        o = ps.board(0.4, 8, 8.5, 1.0, [a, b])     # partial drop of A
        assert o <= 7.0 + 1e-9
        assert 8.5 - o >= 0.0 or credit == "full"


def test_timeout():
    ps = PendingSpend()
    sp = [card(0, 0.0, 3)]
    ps.board(-0.05, 6, 6.4, 1.0, [])
    t = 0.1
    while t < 2.45:
        assert ps.board(t, 6, 6.4 + R * t, 1.0, sp) > 0.0
        t += 0.1
    assert ps.board(2.55, 6, 7.3, 1.0, sp) == 0.0
    assert ps.spends[("card", 0)].state == "timeout"
    assert ps.stats["timeout"] == 1


def test_failed_play_is_not_owed():
    ps = PendingSpend(credit="full")
    ps.board(-0.05, 6, 6.4, 1.0, [])
    assert ps.board(0.2, 6, 6.45, 1.0, [card(0, 0.0, 3)]) == 3.0
    assert ps.board(0.3, 6, 6.5, 1.0, [card(0, 0.0, 3, failed=True)]) == 0.0
    assert ps.spends[("card", 0)].state == "failed"
    assert ps.stats["failed"] == 1


def test_one_cost_card_needs_one():
    ps = PendingSpend(credit="full")
    sp = [card(0, 0.0, 1)]
    ps.board(-0.05, 5, 5.2, 1.0, [])
    assert ps.board(0.1, 5, 5.25, 1.0, sp) == 1.0
    ps.board(0.2, 4, 4.3, 1.0, sp)
    ps.board(0.3, 4, 4.33, 1.0, sp)
    assert ps.spends[("card", 0)].state == "dropped"


def test_dry_run_spend_is_ignored():
    ps = PendingSpend()
    ps.board(-0.05, 5, 5.2, 1.0, [])
    assert ps.board(0.1, 5, 5.25, 1.0, [card(0, 0.0, None)]) == 0.0
    assert not ps.spends


def test_never_below_zero_in_the_loop():
    """The owed can exceed the estimate; each engine build's mvp_loop floors the policy's elixir at 0."""
    ps = PendingSpend(credit="full")
    ps.board(-0.05, 0, 0.6, 3.0, [])
    assert ps.board(0.1, 0, 0.7, 3.0, [card(0, 0.0, 2)]) == 2.0
    src = (REPO / "engine/perception/live/mvp_loop.py").read_text()
    assert "owed = ledger.unconfirmed_cost" in src
    assert "max(0.0, gs.my_elixir - owed)" in src


def test_old_spends_are_not_registered_again():
    logs = []
    ps = PendingSpend(log=logs.append)
    sp = [card(0, 0.0, 2)]
    ps.board(-0.05, 5, 5.0, 1.0, [])
    ps.board(0.1, 5, 5.05, 1.0, sp)
    ps.board(0.2, 3, 3.1, 1.0, sp)
    ps.board(0.3, 3, 3.15, 1.0, sp)
    n = len(logs)
    for k in range(200):                        # the play stays in PlayWatch's list for minutes
        ps.board(0.4 + 0.1 * k, 3, 3.2, 1.0, sp)
    assert len(logs) == n, logs[n:]
    assert ps.stats["spends"] == 1
    # a play first seen more than the timeout after its issue is not owed at all
    ps2 = PendingSpend()
    assert ps2.board(10.0, 5, 5.0, 1.0, [card(3, 7.0, 4)]) == 0.0


def test_owed_counts_a_play_issued_after_the_newest_board():
    ps = PendingSpend()
    ps.board(1.0, 6, 6.2, 1.0, [])
    assert ps.owed() == 0.0
    assert ps.owed([card(0, 1.05, 3)]) == 3.0           # issued after the board, not registered yet
    assert ps.owed([card(0, 1.05, 3, failed=True)]) == 0.0
    ps.board(1.1, 6, 6.25, 1.0, [card(0, 1.05, 3)])
    assert ps.owed([card(0, 1.05, 3)]) == 3.0           # registered now: counted once


def test_board_captured_before_the_issue():
    """A board captured before the issue but processed after it: the play is owed on it, and that
    board becomes the reference."""
    ps = PendingSpend(credit="full")
    ps.board(0.9, 6, 6.1, 1.0, [])
    assert ps.board(0.95, 6, 6.12, 1.0, [card(0, 1.0, 3)]) == 3.0
    s = ps.spends[("card", 0)]
    assert s.ref_t == 0.95


def test_reset():
    ps = PendingSpend()
    ps.board(0.0, 5, 5.0, 1.0, [])
    ps.board(0.1, 5, 5.0, 1.0, [card(0, 0.05, 3)])
    ps.reset()
    assert ps.owed() == 0.0 and not ps.spends and not ps.boards


def test_log_lines():
    logs = []
    ps = PendingSpend(log=logs.append)
    sp = [card(0, 0.0, 4, "Fireball")]
    for t, d, e in M7:
        ps.board(t, d, e, 1.0, sp if t > 0 else [])
    assert any(m.startswith("pending spend: + Fireball 4") for m in logs)
    assert any(m.startswith("pending spend: - Fireball 4 shown by the HUD after") for m in logs)
    assert "dropped 1" in ps.summary() or "drop 1" in ps.summary()


NAMES = {"PENDING", "_pending_spends", "_PEND_ABIL", "pending_spend"}


def _is_flag(test):
    """`ours.pending_spend`, alone or as the first operand of an `and`."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        test = test.values[0]
    return (isinstance(test, ast.Attribute) and test.attr == "pending_spend"
            and isinstance(test.value, ast.Name) and test.value.id == "ours")


def _is_flag_arg(node):
    return (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "add_argument"
            and node.value.args and isinstance(node.value.args[0], ast.Constant)
            and node.value.args[0].value == "--pending-spend")


def test_driver_uses_the_tracker_only_under_the_flag():
    tree = ast.parse(DRIVER.read_text())
    parents = {}
    for p in ast.walk(tree):
        for c in ast.iter_child_nodes(p):
            parents[c] = p
    uses = 0
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id in NAMES:
            uses += 1
            p, ok = n, False
            while p in parents:
                q = parents[p]
                if isinstance(q, ast.If) and _is_flag(q.test) and p in q.body:
                    ok = True
                    break
                p = q
            assert ok, f"driver.py line {n.lineno}: {n.id} used outside `if ours.pending_spend:`"
    assert uses >= 6
    flags = [n for n in ast.walk(tree) if _is_flag_arg(n)]
    assert len(flags) == 1
    kw = {k.arg: k.value for k in flags[0].value.keywords}
    assert isinstance(kw["action"], ast.Constant) and kw["action"].value == "store_true"
    assert "default" not in kw
    assert "off by default" in kw["help"].value


def _flag_blocks(tree):
    """Return (enclosing function name or None, If node) for each `if ours.pending_spend:` block."""
    out = []

    def walk(node, fn):
        for c in ast.iter_child_nodes(node):
            if isinstance(c, ast.If) and _is_flag(c.test):
                out.append((fn, c))
            walk(c, c.name if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef)) else fn)
    walk(tree, None)
    return out


def _run(node, ns):
    mod = ast.Module(body=node.body, type_ignores=[])
    exec(compile(ast.fix_missing_locations(mod), str(DRIVER), "exec"), ns)


def test_driver_flag_blocks_run(tmp_path):
    """Each flag block of driver.py (set-up, per-board hook in bgs, match reset, end summary) runs
    against a real PlayWatch and AbilityWatch, so name or attribute errors fail here."""
    import json
    import time
    import types
    import ability_watch
    import play_watch
    blocks = _flag_blocks(ast.parse(DRIVER.read_text()))
    where = [fn for fn, _ in blocks]
    assert where.count(None) >= 1 and "bgs" in where and "_new_match" in where, where
    logs = []
    ledger = type("ElixirLedger", (), {})
    ns = {"ours": types.SimpleNamespace(pending_spend=True), "PLAYS": play_watch.PlayWatch(),
          "ABIL": ability_watch.AbilityWatch(3.0), "_ABIL": {"mode": "tap"},
          "_ELW": types.SimpleNamespace(ElixirLedger=ledger), "print": lambda *a, **k: logs.append(" ".join(map(str, a))),
          "time": time, "json": json, "RUN": tmp_path}
    setup = [b for fn, b in blocks if fn is None and any(isinstance(s, ast.Assign) and any(
        getattr(t, "id", None) == "PENDING" for t in s.targets) for s in b.body)]
    assert len(setup) == 1
    _run(setup[0], ns)
    assert any(m.startswith("pending spend: ON") for m in logs)
    PL, PEND = ns["PLAYS"], ns["PENDING"]
    # a board, a play of 4, three boards that do not show it, then two that do
    bgs_block = [b for fn, b in blocks if fn == "bgs"][0]

    def board(cap, digit, est):
        loc = dict(ns)
        loc.update(cap=cap, match_s=30.0, hud={}, gs=types.SimpleNamespace(my_elixir=est),
                   state=types.SimpleNamespace(numbers=types.SimpleNamespace(
                       elixir=types.SimpleNamespace(number=digit))))
        _run(bgs_block, loc)
        return loc["hud"]["pending_spend"], ledger().unconfirmed_cost
    h, owed = board(10.0, 6, 6.4)
    assert h["owed"] == 0.0 and owed == 0.0
    PL.issue(10.05, 1, card="Hog Rider", tile=(3, 10), match_s=30.0)
    assert ledger().unconfirmed_cost == 0.0          # no cost yet (record_play sets it)
    PL.cost(4.0)
    assert ledger().unconfirmed_cost == 4.0          # owed before the next board registers it
    for k, (d, e) in enumerate([(6, 6.45), (0, 0.5), (6, 6.5), (2, 2.55), (2, 2.6)]):
        h, owed = board(10.1 + 0.1 * k, d, e)
        if k in (0, 2):
            # owed in full while the digit shows the old 6 (and again after the 0 flash)
            assert owed == pytest.approx(4.0, abs=0.1), (k, owed)
        if k < 3:
            assert h["pending"] and h["pending"][0][0] == "Hog Rider"
        if k == 1:
            # the flash frame itself: the estimate (0.5) is already low, nothing more is taken
            assert 0.5 - owed <= 0.5
    assert owed == 0.0 and not h["pending"]
    assert "playwatch_owed" in h
    # an ability press is a spend too in tap mode
    pr = ns["ABIL"].issue(11.0, cost=3.0)
    assert ledger().unconfirmed_cost == 3.0
    _run([b for fn, b in blocks if fn == "_new_match"][0], ns)
    assert PEND.owed() == 0.0 and not PEND.spends
    del pr
    ends = [b for fn, b in blocks if fn is None and b is not setup[0]]
    assert ends, "no end-of-run summary block"
    for b in ends:
        _run(b, ns)
    assert any(m.lstrip().startswith("pending spend:") and "spends" in m for m in logs)
    assert json.loads((tmp_path / "pending_spend.json").read_text())["dropped"] == 1
