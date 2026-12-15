#!/usr/bin/env python3
"""MatchClock before / after the 2026-11-27 live fix, replayed over recorded
live sessions (recorded files only; nothing touches the phone).

    nice -n 10 .venv/bin/python live_ppo/eval/clock_replay.py [RUN ...] [--jobs 4]
        [--out runs/live_1127pm/clock_replay]

Default runs: every runs/live/2026112* directory whose raw/frames.jsonl has
more than 500 frames.

Stage 1, cached per run in OUT/reads/<run>.jsonl: for every saved in-game
frame, the timer glyph string (video_dataset/detector/hud.py templates), the
value hud.read_timer gives it (the old reader), the value
hud_live.read_timer_strict gives it (the new one) and hud.read_phase (label,
badge). The two values come from the same glyph pass.

Stage 2: the clock BEFORE (live_ppo/hud_live.py.bak_pre_livefix1127, loaded
from the backup) and AFTER (live_ppo/hud_live.MatchClock), fed the same
readings frame by frame, with the driver's match logic (bgs + _seconds: an
in-game gap of more than 20 s is a new match; a clock restart resets and
accepts the restart reading). Per frame: left, read_ok, elapsed, overtime.
Checks the BEFORE replay against what the live driver logged
(perception.jsonl hud.clock at each decision frame), then counts where AFTER
differs from BEFORE, and lists every overtime latch of either clock with the
share of later frames whose overtime label was read (a true overtime shows it).

Stage 3 (elixir): ElixirEstimator replayed per frame on the logged digit
(latency.jsonl board rows) with each clock's multiplier, our plays announced
as the driver does (PlayWatch re-run on the logged boards and taps,
elixir_estimate_replay.announce). The BEFORE replay is checked against the
logged elixir_est. Counts where AFTER differs.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (REPO / "live_ppo", REPO / "video_dataset" / "detector", REPO / "engine" / "python_ai",
          REPO / "engine", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

BACKUP = REPO / "live_ppo" / "hud_live.py.bak_pre_livefix1127"
NEW_MATCH_GAP_S = 20.0          # driver._seconds


def _strings(img, hud):
    x0, y0, x1, y1 = hud.TIMER_ROI
    gs = hud.glyphs(img[y0:y1, x0:x1], 12, 26)
    if not gs:
        return None
    tm = hud._tmpl("timer")
    return "".join(lab for lab in (tm.classify(g)[0] for *_, g in gs) if lab != "x")


def old_value(s):
    """hud.read_timer on a glyph string."""
    if s is None:
        return None
    s = s.replace(":", "")
    if not s.isdigit() or len(s) < 2 or len(s) > 3:
        return None
    return int(s[:-2] or 0) * 60 + int(s[-2:])


def strict_value(s):
    """hud_live.read_timer_strict on a glyph string."""
    if s is None:
        return None
    s = s.replace(":", "")
    if len(s) != 3 or not s.isdigit() or int(s[1:]) > 59:
        return None
    return int(s[0]) * 60 + int(s[1:])


def stage1(args):
    run, out = args
    import cv2  # noqa: PLC0415
    import hud  # noqa: PLC0415
    import hud_live  # noqa: PLC0415
    dst = out / "reads" / f"{run.name}.jsonl"
    if dst.exists():
        return run.name, "cached"
    rows, checked, bad = [], 0, 0
    for line in open(run / "raw" / "frames.jsonl"):
        f = json.loads(line)
        r = {"frame": f["frame"], "t": f["wall_time_ms"] / 1000.0, "in_game": bool(f.get("in_game")),
             "match": f.get("match")}
        if r["in_game"] and f.get("file"):
            img = cv2.imread(str(run / "raw" / f["file"]))
            if img is not None and img.shape[:2] == (976, 549):
                s = _strings(img, hud)
                lab, mult = hud.read_phase(img)
                r.update(s=s, old=old_value(s), new=strict_value(s), label=bool(lab), badge=int(mult))
                if checked < 150 and f["frame"] % 7 == 0:   # the string path = the readers
                    checked += 1
                    bad += (hud.read_timer(img)[0] != r["old"]) + \
                        (hud_live.read_timer_strict(img, hud) != r["new"])
        rows.append(r)
    tmp = dst.with_suffix(".tmp")
    with open(tmp, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    tmp.rename(dst)
    return run.name, f"{len(rows)} rows, reader check {checked - bad}/{checked}"


class _Stub:
    """Stands in for hud.py inside the BEFORE clock: returns the cached reading."""
    def __init__(self):
        self.left, self.lab, self.mult = None, False, 1

    def read_timer(self, _img):
        return self.left, 1.0

    def read_phase(self, _img):
        return self.lab, self.mult


def load_before():
    spec = importlib.util.spec_from_loader(
        "hud_live_before", importlib.machinery.SourceFileLoader("hud_live_before", str(BACKUP)))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["hud_live_before"] = mod      # dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod


def replay(rows, kind, mods):
    """Per in-game row: (match, left, read_ok, elapsed, ot, secs, latch?) for clock kind."""
    import hud_live  # noqa: PLC0415
    clk = mods["before"].MatchClock() if kind == "before" else hud_live.MatchClock()
    stub = _Stub()
    if kind == "before":
        clk.hud = stub
    out = {}
    start = last_in = None
    m = 0
    latches = []
    for r in rows:
        if not r["in_game"]:
            continue
        t = r["t"]
        if start is None or (last_in is not None and t - last_in > NEW_MATCH_GAP_S):
            start = t
            m += 1
            clk.reset()
        last_in = t
        was_ot = clk.overtime
        if "s" not in r:              # not saved / unreadable: no reading this frame
            left, lab, mult = None, False, clk.mult_badge
        else:
            left = r["old"] if kind == "before" else r["new"]
            lab, mult = r["label"], r["badge"]
        if kind == "before":
            stub.left, stub.lab, stub.mult = left, lab, mult
            el = clk.update(None, t)
        else:
            el = clk.feed(left, lab, mult, t)
        if clk.restart:
            start = t
            m += 1
            rr = clk.restart_read
            clk.reset()
            clk._accept(*rr)
            el = clk.elapsed(rr[1])
            was_ot = False
        if clk.overtime and not was_ot:
            latches.append({"match": m, "frame": r["frame"], "t": t, "left": clk.last_left,
                            "ot_start": clk.ot_start, "badge": mult, "label": lab})
        out[r["frame"]] = (m, clk.last_left, clk.read_ok, el, clk.overtime, t - start)
    return out, latches


def label_share_after(rows, latch, per):
    """Share of readable frames of the latch's match, after the latch, with the overtime label read."""
    n = k = 0
    for r in rows:
        if "s" not in r or r["frame"] < latch["frame"]:
            continue
        v = per.get(r["frame"])
        if v is None or v[0] != latch["match"]:
            continue
        n += 1
        k += r["label"]
    return k, n


def live_agreement(run, per):
    """BEFORE replay vs the clock the live driver logged at each decision frame."""
    n = same = 0
    dis = []
    p = run / "perception.jsonl"
    if not p.exists():
        return None
    for line in open(p):
        r = json.loads(line)
        c = (r.get("hud") or {}).get("clock")
        v = per.get(r.get("frame"))
        if not c or v is None:
            continue
        n += 1
        # the decision row is written a frame or so after its frame: a 1 s step may fall between
        lv, rv = c.get("left"), v[1]
        ok = (lv == rv or (lv is not None and rv is not None and abs(lv - rv) <= 1)) \
            and bool(c.get("ot")) == bool(v[4])
        same += ok
        if not ok and len(dis) < 5:
            dis.append((r["frame"], c.get("left"), c.get("ot"), v[1], v[4]))
    return same, n, dis


def elixir_stage(run, rows, pers, mods):
    """ElixirEstimator per frame with each clock's multiplier; -> per frame (est before, est after)."""
    import elixir_estimate as EE  # noqa: PLC0415
    import elixir_estimate_replay as ER  # noqa: PLC0415
    lat = [json.loads(l) for l in open(run / "latency.jsonl")]
    board = {r["fi"]: r for r in lat if r["k"] == "board"}
    fr = [r for r in rows if r["in_game"] and r["frame"] in board]
    frames = [{"frame": r["frame"], "t": float(board[r["frame"]]["cap"]), "tw": r["t"],
               "digit": float(board[r["frame"]]["elixir"]), "hand": board[r["frame"]]["hand"],
               "logged": board[r["frame"]].get("elixir_est")} for r in fr]
    enq = [r for r in lat if r["k"] == "enq"]
    cost_by_seq = {}
    if (run / "plays.json").exists():
        cost_by_seq = {p["seq"]: p.get("cost") for p in json.load(open(run / "plays.json"))}
    plays = []
    for i, r in enumerate(x for x in lat if x["k"] == "tap"):
        slot = enq[i]["slot"] if i < len(enq) else 0
        plays.append({"t": r["t0"], "t_tap": r["t1"], "slot": int(slot), "cost": cost_by_seq.get(i)})
    pending, _owed = ER.announce(frames, plays)
    res = {}
    for kind in ("before", "after"):
        per = pers[kind]
        E = EE.ElixirEstimator()
        cur_m = None
        v = []
        for i, f in enumerate(frames):
            m, _l, _ok, el, _ot, secs = per[f["frame"]]
            if m != cur_m:
                E.reset()
                cur_m = m
            if pending[i]:
                E.own_play(f["tw"])
            ms = el if el is not None else secs
            v.append(E.update(f["tw"], digit=f["digit"], mult=EE.multiplier(float(ms))))
        res[kind] = v
    return frames, res


def analyse(run, out, mods):
    rows = [json.loads(l) for l in open(out / "reads" / f"{run.name}.jsonl")]
    pers, lat = {}, {}
    for kind in ("before", "after"):
        pers[kind], lat[kind] = replay(rows, kind, mods)
    import elixir_estimate as EE  # noqa: PLC0415
    fb, fa = pers["before"], pers["after"]
    frames = sorted(fb)
    readable = sum("s" in r for r in rows)
    reads = Counter()
    for r in rows:
        if "s" in r:
            reads["old"] += r["old"] is not None
            reads["new"] += r["new"] is not None
            reads["old_only"] += r["old"] is not None and r["new"] is None
            reads["new_only"] += r["new"] is not None and r["old"] is None
    d = Counter()
    for fi in frames:
        b, a = fb[fi], fa[fi]
        d["frames"] += 1
        d["left"] += b[1] != a[1]
        d["ot"] += b[4] != a[4]
        d["ot_before"] += bool(b[4])
        d["ot_after"] += bool(a[4])
        eb, ea = b[3], a[3]
        d["elapsed_none_differs"] += (eb is None) != (ea is None)
        d["elapsed_1s"] += eb is not None and ea is not None and abs(eb - ea) > 1.0
        mb = EE.multiplier(float(eb if eb is not None else b[5]))
        ma = EE.multiplier(float(ea if ea is not None else a[5]))
        d["mult"] += mb != ma
        d["match_id"] += b[0] != a[0]
    lt = {k: [dict(x, label_after=label_share_after(rows, x, pers[k])) for x in v] for k, v in lat.items()}
    rep = {"run": run.name, "rows": len(rows), "readable": readable, "reads": dict(reads), "diff": dict(d),
           "latches": lt, "matches": {k: max((v[0] for v in pers[k].values()), default=0) for k in pers},
           "live": live_agreement(run, fb)}
    if d["mult"] and (run / "latency.jsonl").exists():
        frs, est = elixir_stage(run, rows, pers, mods)
        eb = np.array([np.nan if x is None else x for x in est["before"]], float)
        ea = np.array([np.nan if x is None else x for x in est["after"]], float)
        lg = np.array([np.nan if f["logged"] is None else f["logged"] for f in frs], float)
        m = ~np.isnan(lg) & ~np.isnan(eb)
        rep["elixir"] = {
            "frames": len(frs),
            "before_vs_logged_within_0.01": [int(np.sum(np.abs(eb[m] - lg[m]) <= 0.01)), int(m.sum())],
            "after_differs_0.01": int(np.sum(np.abs(ea - eb) > 0.01)),
            "after_floor_differs": int(np.sum(np.floor(ea + 1e-9) != np.floor(eb + 1e-9))),
        }
        if run.name == "20261127-115232":
            rep["elixir"]["case_f16880_16910"] = [
                (f["frame"], f["digit"], f["logged"], round(float(eb[i]), 3), round(float(ea[i]), 3))
                for i, f in enumerate(frs) if 16880 <= f["frame"] <= 16910]
    if run.name == "20261127-115232":
        rep["m9"] = [(fi, fb[fi][1], fb[fi][4], None if fb[fi][3] is None else round(fb[fi][3], 1),
                      fa[fi][1], fa[fi][4], None if fa[fi][3] is None else round(fa[fi][3], 1))
                     for fi in frames if 16380 <= fi <= 16470 or fi in (16891, 16896, 16906, 17200, 18000)]
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=REPO / "runs/live_1127pm/clock_replay")
    a = ap.parse_args()
    runs = [Path(r) for r in a.runs] or [
        d for d in sorted((REPO / "runs/live").glob("2026112*"))
        if (d / "raw/frames.jsonl").exists() and sum(1 for _ in open(d / "raw/frames.jsonl")) > 500]
    (a.out / "reads").mkdir(parents=True, exist_ok=True)
    big = sorted(runs, key=lambda d: -(d / "raw/frames.jsonl").stat().st_size)
    with Pool(a.jobs) as pool:
        for name, msg in pool.imap_unordered(stage1, [(r, a.out) for r in big]):
            print(f"[reads] {name}: {msg}", flush=True)
    mods = {"before": load_before()}
    reps = []
    for r in runs:
        rep = analyse(r, a.out, mods)
        reps.append(rep)
        d = Counter(rep["diff"])
        lv = rep["live"]
        print(f"{r.name}: frames {d['frames']} readable {rep['readable']} | live agree "
              f"{'-' if not lv else f'{lv[0]}/{lv[1]}'} | after!=before left {d['left']} ot {d['ot']} "
              f"el>1s {d['elapsed_1s']} mult {d['mult']} | ot frames {d['ot_before']}->{d['ot_after']} "
              f"| latches {len(rep['latches']['before'])}->{len(rep['latches']['after'])}"
              f"{' | elixir ' + json.dumps(rep['elixir'].get('after_differs_0.01')) if 'elixir' in rep else ''}",
              flush=True)
    (a.out / "summary.json").write_text(json.dumps(reps, indent=1, default=str))
    print("wrote", a.out / "summary.json")


if __name__ == "__main__":
    main()
