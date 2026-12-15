"""Offline replay of --pending-spend on a recorded live session (no phone, no engine, no detector).

    nice -n 10 .venv/bin/python -I live_ppo/eval/pending_spend_replay.py \
        --run runs/live/20261128-032831 --out runs/live_1128/pending_spend

Inputs (all written by the driver during the session):
  latency.jsonl   every board: capture time (cap), processing time (proc), the 4 raw slot reads, the
                  HUD digit, the elixir estimate; every placement issue (enq), tap end, decision.
  plays.json      PlayWatch's rows (issue time, slot, card, cost, landed / failed).
  ability.json    the Hero ability presses (issue time, cost, judged after, state).
  perception.jsonl  the decision rows: the policy's elixir (afford.e_view), MULT, slot costs, the
                  projected mask, the chosen card, the forced coin.
  raw/frames.jsonl + reread/m*.json   match number and match clock (for the report only).

What it does, in time order (issue at its enq time, tap end, board at its processing time, as the
driver's threads did):
  OFF  play_watch.PlayWatch is fed the same events and its owed() (+ the ability's owed, modelled as
       its cost from the press until it was judged) is taken off the estimate: this is the policy's
       elixir as the session ran. It is checked against the logged afford.e_view on every decision.
  ON   live_ppo/pending_spend.PendingSpend is fed the same boards and spends (cards + ability
       presses); its owed() is taken off instead. A play the ON mask refuses at its decision and
       whose cost the HUD never showed (it did not land) is left out of the ON world from then on;
       a refused play that did land stays in (the recorded HUD shows its spend), and is reported as
       a legitimate play delayed, with the time until the ON mask would offer it.
  mask --afford-project's rule on the decision's own MULT and slot costs: playable iff cost > 0 and
       cost <= P, P = min(E + 13 * MULT / 28, 10) if E > 0 else 0.
  truth  [inferred] the elixir at a decision, read back from the HUD 1.5 s later:
       est(cap + 1.5) - 1.5 * RATE * MULT + costs of our spends issued after the decision and shown by
       the HUD by then; rows where the later estimate is >= 9.9 (regeneration lost at the cap), the
       match changed, or a spend in between was not shown are left out.

Outputs: <out>/summary_<credit>.json, <out>/replay_<credit>.txt (the tables in LIVE_FIX_PENDING_SPEND.md);
--credit model (default) or full (PendingSpend's two owed rules).
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "live_ppo")]
import pending_spend  # noqa: E402
import play_watch  # noqa: E402

G_TICKS, R_TICK = 13, 1.0 / 28.0          # --afford-project: DMIN ticks, regen per tick at 1x
AFF_LAND_S = play_watch.PlayWatch.LAND_S + G_TICKS / 10.0
RATE = pending_spend.RATE_1X
CREDIT = ["model"]           # PendingSpend(credit=...): --credit
COST = {"Hog Rider": 4, "Musketeer": 4, "Cannon": 3, "Ice Golem": 2, "Ice Spirit": 1, "Skeletons": 1,
        "Fireball": 4, "The Log": 2}


def load(run: Path):
    boards, taps, abil_taps, decides = [], [], set(), []
    for line in open(run / "latency.jsonl"):
        d = json.loads(line)
        k = d["k"]
        if k == "board":
            boards.append(d)
        elif k == "tap":
            taps.append(d)
        elif k == "ability_tap":
            abil_taps.add(round(d["t0"], 6))
        elif k == "decide":
            decides.append(d)
    taps = [t for t in taps if round(t["t0"], 6) not in abil_taps]
    plays = json.loads((run / "plays.json").read_text())
    ability = json.loads((run / "ability.json").read_text()) if (run / "ability.json").exists() else {}
    presses = [p for p in ability.get("presses", []) if p.get("cost") is not None]
    rows = {}
    for line in open(run / "perception.jsonl"):
        r = json.loads(line)
        if r.get("screen") == "in_game" and r.get("afford") is not None:
            rows[r["frame"]] = r
    frames = {}
    for line in open(run / "raw" / "frames.jsonl"):
        f = json.loads(line)
        frames[f["frame"]] = (f["wall_time_ms"] / 1000.0, f["match"])
    clk = {}
    for p in sorted((run / "reread").glob("m*.json")):
        try:
            clk[int(p.stem[1:])] = json.loads(p.read_text())["clock"]["c"]
        except (ValueError, KeyError):
            pass
    return boards, taps, plays, presses, rows, decides, frames, clk


def p_rule(e, mult):
    return min(e + R_TICK * mult * G_TICKS, 10.0) if e > 0 else 0.0


def allowed(cost, e, mult):
    return cost > 0 and cost <= p_rule(e, mult) + 1e-6


class World:
    """One replay: PlayWatch (always, for landed / failed) and the owed rule under test."""

    def __init__(self, mode, presses, skip=frozenset()):
        self.mode, self.presses, self.skip = mode, presses, set(skip)
        self.pw = play_watch.PlayWatch()
        self.pw.LAND_S = AFF_LAND_S
        self.ps = pending_spend.PendingSpend(credit=CREDIT[0]) if mode == "on" else None
        self.out = {}          # fi -> dict(view, owed, contrib)

    def abil_owed_off(self, t):
        return sum(p["cost"] for p in self.presses if p["t"] <= t < p["t"] + (p.get("judged_after_s") or 0.0))

    def spends(self, t):
        out = [(("card", p.i), p.t, p.cost, p.card, p.state == "failed")
               for p in self.pw.plays[-12:] if p.i not in self.skip]
        for p in self.presses:
            if p["t"] <= t:
                failed = p["state"] == "failed" and t >= p["t"] + (p.get("judged_after_s") or 0.0)
                out.append((("ability", p["seq"]), p["t"], p["cost"], "ability", failed))
        return out

    def board(self, b, mult):
        hand, digit = b["hand"], b["elixir"]
        est = b.get("elixir_est", digit)
        self.pw.frame(b["cap"], hand, digit)
        if self.mode == "off":
            owed = self.pw.owed() + self.abil_owed_off(b["proc"])
            contrib = {}
        else:
            owed = self.ps.board(b["cap"], digit, est, mult, self.spends(b["proc"]))
            contrib = {s.key: s.cost for s in self.ps.spends.values() if s.state == "pending" and s.n_drop == 0}
        view = max(0.0, est - owed)
        self.out[b["fi"]] = {"cap": b["cap"], "est": est, "digit": digit, "owed": owed, "view": view,
                             "contrib": contrib}
        return view


def run_world(mode, events, presses, mult_of, skip=frozenset(), decide_fi=None, rows=None, block_cb=None):
    """events: time-sorted (time, kind, payload). block_cb(world, play_row, decide) -> True to skip."""
    w = World(mode, presses, skip)
    for _t, kind, x in events:
        if kind == "issue":
            if block_cb is not None and block_cb(w, x):
                w.skip.add(x["seq"])
                # still issued into PlayWatch so the tap-end order stays right; never a spend
            p = w.pw.issue(x["t"], x["slot"], card=x["card"], tile=tuple(x["tile"] or (0, 0)),
                           match_s=x["match_s"])
            w.pw.cost(x["cost"])
            assert p.i == x["seq"], (p.i, x["seq"])
        elif kind == "tap":
            w.pw.tap_done(x["t1"], None)
        elif kind == "board":
            w.board(x, mult_of(x["fi"]))
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=REPO / "runs/live/20261128-032831")
    ap.add_argument("--out", type=Path, default=REPO / "runs/live_1128/pending_spend")
    ap.add_argument("--truth-lag", type=float, default=1.5)
    ap.add_argument("--credit", choices=("model", "full"), default="model")
    a = ap.parse_args()
    CREDIT[0] = a.credit
    boards, taps, plays, presses, rows, decides, frames, clk = load(a.run)
    a.out.mkdir(parents=True, exist_ok=True)

    # MULT per board: the nearest decision row's (forward fill by frame)
    row_fis = sorted(rows)

    def mult_of(fi):
        k = bisect.bisect_right(row_fis, fi) - 1
        return float(rows[row_fis[max(k, 0)]]["afford"]["mult"]) if row_fis else 1.0

    events = [(b["proc"], "board", b) for b in boards]
    events += [(p["t"], "issue", p) for p in plays]
    events += [(t["t1"], "tap", t) for t in taps]
    events.sort(key=lambda e: (e[0], {"issue": 0, "tap": 1, "board": 2}[e[1]]))

    # the decision behind each issue: the latest decide on that slot at or before the issue
    dec_by_slot = {}
    for d in decides:
        dec_by_slot.setdefault(d["slot"], []).append(d)
    for v in dec_by_slot.values():
        v.sort(key=lambda d: d["t"])

    def decision_of(play):
        v = dec_by_slot.get(play["slot"], [])
        k = bisect.bisect_right([d["t"] for d in v], play["t"] + 1e-6) - 1
        return v[k] if k >= 0 and play["t"] - v[k]["t"] < 1.0 else None

    def match_t(fi):
        w, m = frames.get(fi, (None, None))
        return m, (None if w is None or m not in clk else round(w - clk[m], 1))

    # ---------------------------------------------------------------- OFF: as the session ran
    off = run_world("off", events, presses, mult_of)
    n_dec = n_match = 0
    worst = []
    for fi, r in rows.items():
        if fi not in off.out:
            continue
        n_dec += 1
        dv = abs(off.out[fi]["view"] - float(r["afford"]["e_view"]))
        n_match += dv <= 0.011
        if dv > 0.011:
            worst.append((round(dv, 3), fi, round(off.out[fi]["view"], 3), r["afford"]["e_view"]))
    worst.sort(reverse=True)

    # ---------------------------------------------------------------- ON, pass 1: every play issued
    on1 = run_world("on", events, presses, mult_of)
    shown = {s.key[1]: s for s in on1.ps.spends.values() if s.key[0] == "card"}
    # spends are forgotten 10 s after they end; keep a full record by re-running with no forgetting
    rec = {}

    class Keep(pending_spend.PendingSpend):
        def board(self, *aa, **kk):
            o = super().board(*aa, **kk)
            for s in self.spends.values():
                rec[s.key] = s
            return o
    w1 = World("on", presses)
    w1.ps = Keep(credit=CREDIT[0])
    for _t, kind, x in events:
        if kind == "issue":
            w1.pw.issue(x["t"], x["slot"], card=x["card"], tile=tuple(x["tile"] or (0, 0)), match_s=x["match_s"])
            w1.pw.cost(x["cost"])
        elif kind == "tap":
            w1.pw.tap_done(x["t1"], None)
        else:
            w1.board(x, mult_of(x["fi"]))
    shown = {k[1]: s for k, s in rec.items() if k[0] == "card"}

    # ---------------------------------------------------------------- ON, pass 2: the ON world
    blocked = {}

    def block_cb(w, play):
        d = decision_of(play)
        if d is None or d["fi"] not in w.out or d["fi"] not in rows:
            return False
        r = rows[d["fi"]]
        cost = r["afford"]["costs"][play["slot"]]
        e_on = w.out[d["fi"]]["view"]
        if allowed(cost, e_on, float(r["afford"]["mult"])):
            return False
        s = shown.get(play["seq"])
        spent = s is not None and s.state == "dropped"
        blocked[play["seq"]] = {"fi": d["fi"], "e_on": round(e_on, 3), "e_off": r["afford"]["e_view"],
                                "cost": cost, "spent": spent, "state": play["state"]}
        return not spent            # a play the HUD never showed leaves the ON world
    on = run_world("on", events, presses, mult_of, block_cb=block_cb)

    # ---------------------------------------------------------------- the audit's 9 not-landed plays
    # as runs/live_1128/audit/stale_spend.py: every perception row, not only the decision rows
    R = []
    for line in open(a.run / "perception.jsonl"):
        r = json.loads(line)
        if r["frame"] in frames:
            r["_w"], r["_m"] = frames[r["frame"]]
            R.append(r)
    R.sort(key=lambda r: r["frame"])
    play_rows = [i for i, r in enumerate(R) if (r.get("decision") or {}).get("card") and r.get("screen") == "in_game"]

    def landed_audit(i):
        r = R[i]
        card = r["decision"]["card"]
        later = [R[j] for j in range(i + 1, len(R)) if R[j]["_m"] == r["_m"] and 1.6 <= R[j]["_w"] - r["_w"] <= 3.0
                 and R[j].get("hand")]
        return None if not later else not all(card in x["hand"] for x in later)
    nl_audit = {R[i]["frame"] for i in play_rows if landed_audit(i) is False}
    seq_of_fi = {}
    for p in plays:
        d = decision_of(p)
        if d is not None:
            seq_of_fi[d["fi"]] = p["seq"]

    on_fis = sorted(on.out)

    def first_offer(seq, fi0, cost, mult, own_out=True):
        """Seconds from the decision on board fi0 to the first later decision row at which the ON
        mask offers `cost` (the card held back: its own spend not counted), within 4 s."""
        t0 = on.out[fi0]["cap"]
        s = shown.get(seq)
        drop_t = s.t_end if (s is not None and s.state == "dropped") else None
        m0 = frames[fi0][1]
        for fi in row_fis:
            if fi <= fi0 or fi not in on.out:
                continue
            if frames[fi][1] != m0:
                break
            o = on.out[fi]
            if o["cap"] - t0 > 4.0:
                break
            own = o["contrib"].get(("card", seq), 0.0)
            e = o["est"] - (o["owed"] - own)
            if drop_t is not None and o["cap"] >= drop_t:
                e += cost                   # its spend shows in the recorded HUD from here on
            e = max(0.0, e)
            if allowed(cost, e, float(rows[fi]["afford"]["mult"])):
                return round(o["cap"] - t0, 2), fi
        return None, None

    lines = []
    lines.append(f"run {a.run}; PendingSpend credit={a.credit}")
    lines.append(f"OFF replay vs the logged policy elixir (afford.e_view): {n_match} of {n_dec} decisions within 0.01")
    if worst:
        lines.append("   largest OFF mismatches (diff, frame, replay, logged): " + str(worst[:8]))

    nine = []
    for fi in sorted(nl_audit):
        r = rows[fi]
        seq = seq_of_fi.get(fi)
        m, mt = match_t(fi)
        card = r["decision"]["card"]
        slot = r["decision"]["slot"]
        cost = r["afford"]["costs"][slot]
        mult = float(r["afford"]["mult"])
        e_off, e_on = r["afford"]["e_view"], round(on.out[fi]["view"], 3)
        blk = not allowed(cost, e_on, mult)
        dly, fi2 = first_offer(seq, fi, cost, mult) if blk else (0.0, fi)
        nine.append({"match": m, "t": mt, "frame": fi, "seq": seq, "card": card, "cost": cost,
                     "e_off": e_off, "e_on": e_on, "blocked": blk, "offered_after_s": dly,
                     "pw_state": next((p["state"] for p in plays if p["seq"] == seq), None)})
    lines.append("")
    lines.append("the audit's not-landed plays (card still in hand 1.6-3 s later):")
    for x in nine:
        lines.append(f"   m{x['match']} t{x['t']} {x['card']} ({x['cost']:g}): policy elixir OFF {x['e_off']:.2f} -> "
                     f"ON {x['e_on']:.2f}; {'BLOCKED' if x['blocked'] else 'still offered'}"
                     + (f", offered again after {x['offered_after_s']} s" if x['blocked'] and x['offered_after_s']
                        is not None else (", not offered within 4 s" if x["blocked"] else ""))
                     + f" (PlayWatch: {x['pw_state']})")

    # PlayWatch-failed plays not in the audit's list
    pw_failed = [p for p in plays if p["state"] == "failed"]
    extra = []
    for p in pw_failed:
        d = decision_of(p)
        if d is None or d["fi"] in nl_audit or d["fi"] not in rows:
            continue
        r = rows[d["fi"]]
        m, mt = match_t(d["fi"])
        cost = r["afford"]["costs"][p["slot"]]
        e_on = round(on.out[d["fi"]]["view"], 3)
        extra.append({"match": m, "t": mt, "card": p["card"], "cost": cost, "e_off": r["afford"]["e_view"],
                      "e_on": e_on, "blocked": not allowed(cost, e_on, float(r["afford"]["mult"]))})
    lines.append("PlayWatch 'failed' plays the audit counted as landed:")
    for x in extra:
        lines.append(f"   m{x['match']} t{x['t']} {x['card']} ({x['cost']:g}): OFF {x['e_off']:.2f} -> ON {x['e_on']:.2f}; "
                     f"{'BLOCKED' if x['blocked'] else 'still offered'}")

    # ---------------------------------------------------------------- legitimate plays held back
    legit = []
    for seq, b in sorted(blocked.items()):
        if not b["spent"]:
            continue
        p = plays[seq]
        m, mt = match_t(b["fi"])
        mult = float(rows[b["fi"]]["afford"]["mult"])
        dly, fi2 = first_offer(seq, b["fi"], b["cost"], mult)
        legit.append({"match": m, "t": mt, "seq": seq, "card": p["card"], "cost": b["cost"], "e_off": b["e_off"],
                      "e_on": b["e_on"], "offered_after_s": dly, "pw_state": p["state"],
                      "audit_landed": b["fi"] not in nl_audit})
    lines.append("")
    n_plays = len(plays)
    lines.append(f"plays the ON mask refuses although the HUD later showed their cost: {len(legit)} of {n_plays}")
    for x in legit:
        lines.append(f"   m{x['match']} t{x['t']} {x['card']} ({x['cost']:g}): OFF {x['e_off']:.2f} -> ON {x['e_on']:.2f}; "
                     + (f"offered again after {x['offered_after_s']} s" if x["offered_after_s"] is not None
                        else "not offered within 4 s") + f" (PlayWatch {x['pw_state']})")
    dl = sorted(x["offered_after_s"] for x in legit if x["offered_after_s"] is not None)
    if dl:
        lines.append(f"   delay: median {dl[len(dl) // 2]} s, max {dl[-1]} s, mean {sum(dl) / len(dl):.2f} s")

    # ---------------------------------------------------------------- every decision: view, mask, truth
    diff, mask_diff, forced_lost = [], 0, 0
    mask_fewer = mask_more = mask_play = 0
    truth_err = {"off": [], "on": []}
    caps = [on.out[fi]["cap"] for fi in on_fis]
    for fi in row_fis:
        if fi not in on.out or fi not in off.out:
            continue
        r = rows[fi]
        e_off, e_on = float(r["afford"]["e_view"]), on.out[fi]["view"]
        mult = float(r["afford"]["mult"])
        if abs(e_on - e_off) > 0.011:
            diff.append(e_off - e_on)
        costs = r["afford"]["costs"]
        m_off = [allowed(c, e_off, mult) for c in costs]
        m_on = [allowed(c, e_on, mult) for c in costs]
        if m_off != m_on:
            mask_diff += 1
            mask_fewer += sum(m_on) < sum(m_off)
            mask_more += sum(m_on) > sum(m_off)
            mask_play += bool((r.get("decision") or {}).get("card"))
        if (r.get("v3") or {}).get("forced_play") and e_on < 9.5 - 1e-4:
            forced_lost += 1
        # truth [inferred]
        t0 = on.out[fi]["cap"]
        k = bisect.bisect_left(caps, t0 + a.truth_lag)
        if k >= len(caps):
            continue
        fi2 = on_fis[k]
        if frames[fi2][1] != frames[fi][1] or on.out[fi2]["est"] >= 9.9 or caps[k] - t0 > a.truth_lag + 0.3:
            continue
        add, ok = 0.0, True
        for s in rec.values():
            if t0 < s.t <= caps[k] and s.key[0] in ("card", "ability"):
                if s.state == "dropped" and s.t_end <= caps[k]:
                    add += s.cost
                elif s.state == "failed":
                    pass
                else:
                    ok = False
        if not ok:
            continue
        truth = on.out[fi2]["est"] - RATE * mult * (caps[k] - t0) + add
        truth_err["off"].append((e_off - truth, fi))
        truth_err["on"].append((e_on - truth, fi))
    lines.append("")
    lines.append(f"decisions where the policy's elixir differs (ON vs OFF): {len(diff)} of {len(row_fis)}; "
                 + (f"ON lower by median {sorted(diff)[len(diff) // 2]:.2f}, max {max(diff):.2f}; "
                    f"ON higher on {sum(1 for d in diff if d < 0)}" if diff else ""))
    lines.append(f"decisions where the playable set changes: {mask_diff} (fewer cards {mask_fewer}, more {mask_more}; "
                 f"on a decision that played a card {mask_play}); leak-floor forced decisions no longer "
                 f"forced: {forced_lost} of {sum(1 for r in rows.values() if (r.get('v3') or {}).get('forced_play'))}")

    def err_line(name):
        e = [x for x, _ in truth_err[name]]
        n = len(e)
        over = sum(1 for x in e if x > 0.5)
        over1 = sum(1 for x in e if x > 1.0)
        under = sum(1 for x in e if x < -0.5)
        under1 = sum(1 for x in e if x < -1.0)
        mae = sum(abs(x) for x in e) / max(1, n)
        return (f"   {name.upper()}: n {n}, mean |err| {mae:.3f}, over by > 0.5 {over} (> 1.0 {over1}), "
                f"under by > 0.5 {under} (> 1.0 {under1})")
    lines.append(f"policy elixir vs the HUD {a.truth_lag:g} s later [inferred truth]:")
    lines.append(err_line("off"))
    lines.append(err_line("on"))
    # near our own plays only
    near = set()
    for p in plays:
        for fi in row_fis:
            if fi in on.out and 0 < on.out[fi]["cap"] - p["t"] <= 2.5:
                near.add(fi)
    for name in ("off", "on"):
        e = [x for x, fi in truth_err[name] if fi in near]
        lines.append(f"   {name.upper()} within 2.5 s after one of our plays: n {len(e)}, over by > 1.0 "
                     f"{sum(1 for x in e if x > 1.0)}, under by > 1.0 {sum(1 for x in e if x < -1.0)}, "
                     f"mean err {sum(e) / max(1, len(e)):+.3f}")

    st = on.ps.stats
    lags = sorted(st["lags"])
    lines.append("")
    lines.append(f"ON tracker: {st['spends']} spends; HUD drop {st['dropped']} (lag median "
                 f"{lags[len(lags) // 2] if lags else None} s, p90 {lags[int(0.9 * len(lags))] if lags else None}, "
                 f"max {lags[-1] if lags else None}); timeout {st['timeout']}; failed {st['failed']}")
    to = [s for s in rec.values() if s.state == "timeout"]
    lines.append(f"   timeouts (all plays issued): {len(to)}: "
                 + "; ".join(f"{s.label} {s.cost:g} HUD {s.ref_digit:g} -> {[d for _, d in s.seen][:8]}" for s in to[:12]))

    txt = "\n".join(lines) + "\n"
    (a.out / f"replay_{a.credit}.txt").write_text(txt)
    (a.out / f"summary_{a.credit}.json").write_text(json.dumps({
        "credit": a.credit,
        "run": str(a.run), "off_match": [n_match, n_dec], "off_worst": worst[:20], "nine": nine,
        "pw_failed_extra": extra, "legit_blocked": legit, "view_diff_n": len(diff), "mask_diff": mask_diff,
        "mask_fewer": mask_fewer, "mask_more": mask_more, "mask_on_play": mask_play, "forced_lost": forced_lost, "tracker": {k: v for k, v in st.items() if k != "lags"}, "lags": lags,
        "timeouts": [{"label": s.label, "cost": s.cost, "seen": s.seen} for s in to],
    }, indent=1))
    print(txt)


if __name__ == "__main__":
    main()
