"""Our own spend that the HUD digit does not show yet (driver flag --pending-spend, default off).

The problem (runs/live_1128/AUDIT.md s5, audit/stale_spend.txt): after one of our plays the HUD's
elixir digit shows the old value for a few tenths of a second, so a second card chosen 0.5 s later
sees elixir that is already gone, and the game refuses it (7 of the 9 plays that never landed in
20261128-032831). PlayWatch.owed() was meant to cover that window, but its "the bar has dropped"
test reads one board: the drop animation flashes the digit to 0 for one frame (152 single-frame
flashes in that session, never two frames), e_max - 0 >= cost - 1 marks the play paid, and the
digit then shows the old value again (4, 4, ... then 1) with nothing subtracted.

The rule here, for each spend (a card placement or a Hero ability press) issued at time t with
cost c:

  ref        the newest board captured at or before t: its capture time and the policy's elixir
             on it before any owed is taken off (the --elixir-est estimate, else the reading).
  without    the HUD value we would expect now if this spend had never happened:
                 min(10, ref_est + RATE * mult * (now - ref_t))  -  (costs of our other spends
                 whose drop was seen after ref)
             i.e. regeneration since t is counted, and so are our other plays' drops, so neither
             regeneration nor a stacked play is taken for this one (no double counting).
  dropped    the digit on this board is <= floor(without) - max(1, c - 1): at least c - 1 below
             (the digit is whole numbers and sometimes shows a partial drop first, 5 -> 4 -> 1;
             a 1-cost card needs 1).
  cleared    dropped on CONFIRM (2) readings in a row (a one-frame 0 flash is not a drop), or
             TIMEOUT_S (2.5 s) after t, or the spend's tracker says it failed (the card never
             left its slot / came back; the ability press did not register).
  owed       sum of c over spends not cleared, leaving out a spend whose drop shows on this very
             board (the first of the two readings: the estimate already has it).
  credit     "model" (default): owed is also at most est - M, M = the elixir the spends leave when
             each is taken on its issue, counted from the oldest pending spend's reference board
             (its elixir, regeneration in between, capped at 10 at each step; spends shown after
             that board subtracted). The digit often shows a partial drop first (5 -> 4 for a
             4-cost): est is then 1 lower already, and subtracting all of c would take that 1
             twice. "full": the sum above only (the brief's literal rule).

The driver subtracts `owed` from the policy's elixir (floored at 0) in place of PlayWatch.owed() +
AbilityWatch.owed(), so it reaches the observation's elixir scalar and, through it, the
affordability mask (and the --afford-project / --leak-floor rules built on it).

Times are one clock (the driver uses perf_counter: issue times and board capture times). Pure
Python, no engine import: tested in eval/test_pending_spend.py, replayed on a recorded session by
eval/pending_spend_replay.py.
"""
from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass, field

RATE_1X = 1.0 / 2.8      # elixir per second at 1x (engine ELIXIR_REGEN_RATE 1/28 per tick, 10 ticks/s)
CAP = 10.0


@dataclass
class Spend:
    key: tuple                       # ("card", PlayWatch seq) / ("ability", AbilityWatch seq)
    t: float                         # issue time
    cost: float
    label: str = ""
    ref_t: float | None = None       # capture time of the reference board (newest at or before t)
    ref_est: float | None = None     # the policy's elixir on it, before owed
    ref_digit: float | None = None
    state: str = "pending"           # pending | dropped | timeout | failed
    n_drop: int = 0                  # consecutive readings that show the drop
    t_end: float | None = None       # board capture time at which it was cleared
    d_end: float | None = None       # the digit then
    why: str = ""
    seen: list = field(default_factory=list)   # (dt, digit) after the issue, for the log (first few)


class PendingSpend:
    TIMEOUT_S = 2.5
    CONFIRM = 2
    HISTORY = 64          # boards kept to find a spend's reference board

    def __init__(self, timeout_s=None, confirm=None, rate=RATE_1X, log=None, credit="model"):
        self.timeout_s = float(self.TIMEOUT_S if timeout_s is None else timeout_s)
        self.confirm = int(self.CONFIRM if confirm is None else confirm)
        if credit not in ("model", "full"):
            raise ValueError(f"credit: 'model' or 'full', not {credit!r}")
        self.credit = credit
        self.rate = float(rate)
        self.log = log                       # callable(str) or None
        self.spends: dict = {}               # key -> Spend, in issue order
        self.boards: deque = deque(maxlen=self.HISTORY)   # (cap, est, digit)
        self._owed = 0.0
        self._last = None                    # (cap, digit, est, mult) of the newest board
        self._lock = threading.Lock()
        self.stats = {"spends": 0, "dropped": 0, "timeout": 0, "failed": 0, "lags": []}

    # ---------------------------------------------------------------- one board
    def board(self, t, digit, est, mult=1.0, spends=()) -> float:
        """Fold one board in and return what is owed on it.

        t: capture time; digit: the HUD's integer reading (None: not read); est: the policy's
        elixir on this board before any owed (the estimate, or the reading); mult: regeneration
        multiplier (1, 2, 3); spends: every recent spend as (key, t_issue, cost, label, failed),
        cost None for one that was not sent (dry run) -- those are ignored."""
        with self._lock:
            t = float(t)
            dg = None if digit is None else float(digit)
            es = None if est is None else float(est)
            if es is None:
                es = dg
            # 1. new spends; failures
            for key, ti, cost, label, failed in spends:
                if cost is None:
                    continue
                s = self.spends.get(key)
                if s is None:
                    if t - float(ti) >= self.timeout_s:
                        continue                 # too old to be owed (or already forgotten)
                    s = Spend(key, float(ti), float(cost), label or "")
                    self._set_ref(s, t, es, dg)
                    self.spends[key] = s
                    self.stats["spends"] += 1
                    self._say(f"pending spend: + {s.label or key[0]} {s.cost:g} "
                              f"(elixir {_f(s.ref_est)}, digit {_f(s.ref_digit, 0)} on the board "
                              f"{(s.t - s.ref_t) if s.ref_t is not None else 0:.2f} s before the issue)")
                if failed and s.state in ("pending", "dropped"):
                    was = s.state
                    s.state, s.t_end, s.d_end, s.why = "failed", t, dg, "its tracker judged it failed"
                    if was == "pending":
                        self.stats["failed"] += 1
                        self._say(f"pending spend: - {s.label or key[0]} {s.cost:g} failed after "
                                  f"{t - s.t:.2f} s (not spent)")
            # 2. a board captured before an issue (processed after it) is a newer reference
            for s in self.spends.values():
                if s.state == "pending" and t <= s.t and (s.ref_t is None or t > s.ref_t):
                    s.ref_t, s.ref_est, s.ref_digit = t, es, dg
            # 3. drops and timeouts, in issue order
            owed = 0.0
            order = sorted(self.spends.values(), key=lambda x: x.t)
            for s in order:
                if s.state != "pending":
                    continue
                if t > s.t:
                    if len(s.seen) < 12 and dg is not None:
                        s.seen.append((round(t - s.t, 2), dg))
                    if t - s.t >= self.timeout_s:
                        s.state, s.t_end, s.d_end = "timeout", t, dg
                        s.why = f"no drop in {self.timeout_s:g} s"
                        self.stats["timeout"] += 1
                        self._say(f"pending spend: - {s.label or s.key[0]} {s.cost:g} timed out after "
                                  f"{t - s.t:.2f} s (HUD {_f(s.ref_digit, 0)} -> {_f(dg, 0)}, readings "
                                  f"{[d for _, d in s.seen]})")
                        continue
                    if dg is not None and s.ref_est is not None:
                        without = self._without(s, t, mult, order)
                        need = max(1, int(round(s.cost)) - 1)
                        if dg <= math.floor(without + 1e-6) - need:
                            s.n_drop += 1
                        else:
                            s.n_drop = 0
                        if s.n_drop >= self.confirm:
                            s.state, s.t_end, s.d_end = "dropped", t, dg
                            s.why = f"HUD {_f(s.ref_digit, 0)} -> {dg:g} (expected without it {without:.2f})"
                            self.stats["dropped"] += 1
                            self.stats["lags"].append(round(t - s.t, 3))
                            self._say(f"pending spend: - {s.label or s.key[0]} {s.cost:g} shown by the HUD "
                                      f"after {t - s.t:.2f} s: {s.why}")
                            continue
                if s.n_drop == 0:
                    owed += s.cost
            # 3b. "model" credit: never more than the elixir the spends leave, counted from the
            # oldest pending spend's reference board (a partial drop 5 -> 4 is not taken twice)
            pend = [s for s in order if s.state == "pending"]
            if self.credit == "model" and pend and es is not None and pend[0].ref_est is not None:
                owed = min(owed, max(0.0, es - self._model(pend[0], t, mult, order)))
            # 4. forget old ones; remember the board
            for k in [k for k, s in self.spends.items() if s.state != "pending" and t - s.t > 10.0]:
                del self.spends[k]
            self.boards.append((t, es, dg))
            self._owed = owed
            self._last = (t, dg, es, float(mult))
            return owed

    def owed(self, spends=()) -> float:
        """What is owed on the newest board (what the driver takes off the policy's elixir), plus
        the cost of any spend in `spends` (same tuples as board()) issued since and not registered
        yet: it is registered, with its reference board, by the next board()."""
        with self._lock:
            now = self._last[0] if self._last else None
            extra = 0.0
            for key, ti, cost, _label, failed in spends:
                if cost is None or failed or key in self.spends:
                    continue
                if now is not None and now - float(ti) >= self.timeout_s:
                    continue                     # old (or forgotten): not owed
                extra += float(cost)
            return self._owed + extra

    def pending(self) -> list:
        """[label, cost, seconds since the issue, consecutive drop readings] of each spend still owed."""
        with self._lock:
            now = self._last[0] if self._last else None
            return [[s.label, s.cost, None if now is None else round(now - s.t, 2), s.n_drop]
                    for s in sorted(self.spends.values(), key=lambda x: x.t) if s.state == "pending"]

    def reset(self) -> None:
        """A new match: nothing of ours is in flight across the menu."""
        with self._lock:
            self.spends.clear()
            self.boards.clear()
            self._owed = 0.0
            self._last = None

    def summary(self) -> str:
        st = self.stats
        lags = sorted(st["lags"])
        med = lags[len(lags) // 2] if lags else None
        return (f"pending spend: {st['spends']} spends; cleared by the HUD drop {st['dropped']}"
                + (f" (median {med:.2f} s, max {lags[-1]:.2f} s after the issue)" if lags else "")
                + f", timed out {st['timeout']}, failed {st['failed']}")

    # ---------------------------------------------------------------- helpers
    def _set_ref(self, s, t, es, dg):
        """The newest board captured at or before the issue (this one if it is)."""
        if t <= s.t:
            s.ref_t, s.ref_est, s.ref_digit = t, es, dg
            return
        for bt, be, bd in reversed(self.boards):
            if bt <= s.t:
                s.ref_t, s.ref_est, s.ref_digit = bt, be, bd
                return
        # no board before the issue (the first board of a run): this one stands in
        s.ref_t, s.ref_est, s.ref_digit = t, es, dg

    def _without(self, s, t, mult, order) -> float:
        """The HUD value expected now had `s` never been issued."""
        regen = self.rate * float(mult) * max(0.0, t - s.ref_t)
        other = sum(o.cost for o in order
                    if o is not s and o.state == "dropped" and o.t_end is not None and s.ref_t < o.t_end <= t)
        return min(CAP, s.ref_est + regen) - other

    def _model(self, s1, t, mult, order) -> float:
        """The elixir now if every spend since s1's reference board was taken on its issue:
        that board's elixir, less the spends issued before it and shown after it, then each
        later spend (pending or shown, not failed) taken at its issue with regeneration in
        between, capped at 10 at every step."""
        r = self.rate * float(mult)
        e = s1.ref_est - sum(o.cost for o in order if o is not s1 and o.state == "dropped"
                             and o.t <= s1.ref_t and o.t_end is not None and o.t_end > s1.ref_t)
        tt = s1.ref_t
        for o in order:
            if (o is s1 or o.t > s1.ref_t) and o.state in ("pending", "dropped"):
                step = min(o.t, t)
                e = min(CAP, e + r * max(0.0, step - tt)) - o.cost
                tt = max(tt, step)
        return min(CAP, e + r * max(0.0, t - tt))

    def _say(self, msg):
        if self.log is not None:
            self.log(msg)


def _f(x, nd=2):
    return "?" if x is None else (f"{x:.{nd}f}" if nd else f"{x:g}")
