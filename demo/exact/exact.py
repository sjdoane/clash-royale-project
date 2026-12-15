"""Shared harness for the exact-situation fidelity study (a copy for demo/: simrun.py replays a scenario).
The live-match readers below need the private recordings of runs/live; the demo uses only the scenario
replay (simrun.run) and OUR_DECK.


Real side: one recorded live match -> match clock, per-frame detections in ENGINE coordinates,
our own plays (exact tile, tap time), the re-read opponent plays (draft), tower health series.
Clock: match second = raw.yolo "t" - J["clock"]["c"]   (J = runs/live/<run>/reread/m<k>.json).
Own plays: plays.json "t" is in the latency time base; latency cap - yolo t is one constant per
session (0.5 ms spread), so match second = plays.t - OFF[session] - c.

Coordinates: engine x 0..17, y 0..33 (team 0 at the bottom, cell index = cell centre).
Detector boxes are in ref px; unit_tracker.ground_point(d, kind) gives the detector-grid ground point
(18 x 32, y = 0 our side); row_cont() maps the 32 visual rows to the engine's 34 (tower-anchored),
then CAL (fitted by cal_fit.py on our own plays with known engine tiles) removes the remaining bias.
"""
import gzip
import json
import math
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root (demo/exact/..)
OUT = os.path.join(REPO, "runs", "exact")      # outputs of the command-line tools (the demo uses a temp folder)
for p in (REPO, os.path.join(REPO, "evals", "tools"), os.path.join(REPO, "live_ppo"),
          os.path.join(REPO, "video_dataset", "detector")):
    if p not in sys.path:
        sys.path.insert(0, p)
from unit_tracker import ground_point  # noqa: E402

SESS = {"s1128": "20261128-032831", "s1127b": "20261127-115232", "s1127a": "20261127-010105",
        "s1125": "20261125-222630"}
OUR_DECK = [125, 168, 129, 15, 40, 72, 33, 7]   # evo Skeletons, Hero Musketeer, evo Cannon, Hog, Ice Golem, Ice Spirit, Log, Fireball

# detector class -> engine card name of the body (our classes and the common opponent ones)
FLYERS = {"bat", "bat-ev1", "minion", "minion-horde", "baby-dragon", "balloon", "balloon-hero", "inferno-dragon",
          "lava-hound", "lava-pup", "mega-minion", "skeleton-dragon", "electro-dragon", "phoenix", "flying-machine",
          "minion-giant"}
BUILDINGS = {"cannon", "cannon-ev1", "tesla", "tesla-ev1", "inferno-tower", "bomb-tower", "goblin-cage", "goblin-hut",
             "furnace", "furnace-ev1", "tombstone", "mortar", "mortar-ev1", "x-bow", "elixir-collector",
             "barbarian-hut", "goblin-drill", "goblin-drill-ev1"}


def kind_of(cls):
    if cls in BUILDINGS:
        return "bld"
    if cls in FLYERS:
        return "fly"
    return "troop"


def row_cont(r):
    """Continuous detector row (32) -> engine row (34), tower-anchored piecewise-linear."""
    knots = [(0, 0), (13, 13), (14, 15), (15, 16), (16, 17), (17, 18), (18, 20), (31, 33)]
    xs, ys = zip(*knots)
    return float(np.interp(r, xs, ys, left=r, right=r + 2))


_CAL = None


def cal():
    global _CAL
    if _CAL is None:
        f = os.path.join(OUT, "cal", "cal.json")
        _CAL = json.load(open(f)) if os.path.exists(f) else {}
    return _CAL


def det_xy(d):
    """Detection -> engine (x, y), calibrated per kind (troop / fly / bld) if cal.json exists."""
    k = kind_of(d["cls"].split("@")[0])
    gx, gy = ground_point(d, k)
    x, y = gx, row_cont(gy)
    c = cal().get(k) or cal().get("troop")
    if c:
        x = c["ax"] * x + c["bx"]
        y = y + c["by"]
    return float(x), float(y)


def session_offset(run):
    """latency cap - yolo t (s), one constant per session."""
    lat = {}
    with open(os.path.join(REPO, "runs", "live", run, "latency.jsonl")) as f:
        for i, l in enumerate(f):
            d = json.loads(l)
            if "fi" in d and "cap" in d:
                lat[d["fi"]] = d["cap"]
            if len(lat) > 400:
                break
    off = []
    with open(os.path.join(REPO, "runs", "live", run, "raw.yolo.jsonl")) as f:
        for l in f:
            y = json.loads(l)
            if y["frame"] in lat:
                off.append(lat[y["frame"]] - y["t"])
            if len(off) > 300:
                break
    return float(np.median(off))


class Match:
    """One recorded match. sess in SESS, m = reread match number (m1.json -> 1)."""

    _frames_cache = {}

    def __init__(self, sess, m):
        self.sess, self.m = sess, int(m)
        self.run = SESS[sess]
        self.dir = os.path.join(REPO, "runs", "live", self.run)
        self.J = json.load(open(os.path.join(self.dir, "reread", f"m{self.m}.json")))
        self.c = float(self.J["clock"]["c"])
        self.wall = self.J["wall"]
        self.off = session_offset(self.run)

    # -- frames ------------------------------------------------------------------------------
    def frames(self, t0=None, t1=None):
        """[(frame, match t, dets)] of this match (optionally t0 <= t <= t1)."""
        key = (self.run, self.m)
        if key not in Match._frames_cache:
            out = []
            w0, w1 = self.wall
            with open(os.path.join(self.dir, "raw.yolo.jsonl")) as f:
                for l in f:
                    y = json.loads(l)
                    if y["t"] < w0 - 3:
                        continue
                    if y["t"] > w1 + 3:
                        break
                    out.append((int(y["frame"]), float(y["t"]) - self.c, y["dets"]))
            Match._frames_cache = {key: out}
        fr = Match._frames_cache[key]
        if t0 is None:
            return fr
        return [x for x in fr if t0 <= x[1] <= t1]

    def frame_path(self, frame):
        return os.path.join(self.dir, "raw", f"f{frame:06d}.jpg")

    # -- plays ---------------------------------------------------------------------------------
    def own_plays(self):
        """Our plays from plays.json: card, engine tile (x, y), t_issue / t_tap_end in match seconds."""
        P = json.load(open(os.path.join(self.dir, "plays.json")))
        w0, w1 = self.wall
        out = []
        for p in P:
            ty = p["t"] - self.off
            if not (w0 - 1 <= ty <= w1 + 1):
                continue
            if p.get("state") not in ("landed", None):
                continue
            t = ty - self.c
            out.append({"card": p["card"], "tile": list(p["tile"]), "t_issue": round(t, 3),
                        "t_tap_end": round(t + float(p.get("tap_end_after_s") or 0.0), 3), "seq": p["seq"],
                        "state": p.get("state")})
        return out

    def opp_plays_reread(self):
        """Draft opponent plays (re-reader), xy converted to engine coordinates (x, row_cont(y32))."""
        out = []
        for p in self.J.get("plays", []):
            x, y = p["xy"]
            out.append({"t": p["t"], "card": p["card"], "form": p.get("form", ""), "xy32": [x, y],
                        "xy": [float(x), row_cont(float(y))], "kind": p.get("kind")})
        return out

    # -- towers --------------------------------------------------------------------------------
    RR_KEYS = ["own_king", "own_princess_left", "own_princess_right", "opp_king", "opp_princess_left",
               "opp_princess_right"]

    def tower_series(self):
        """{key: [(t, hp or 0 if dead)]} from the per-frame re-read (measured points only)."""
        tr = self.J.get("towers_reread") or {}
        out = {}
        for k in self.RR_KEYS:
            pts = []
            for w, hp, mx, meas, dead in tr.get("series", {}).get(k, []):
                if dead:
                    pts.append((w - self.c, 0.0))
                elif meas and hp is not None:
                    pts.append((w - self.c, float(hp)))
            out[k] = pts
        return out

    def tower_hp(self, t):
        """(6,) health at match second t: own king, own L, own R, opp king, opp L, opp R."""
        ser = self.tower_series()
        out = []
        for j, k in enumerate(self.RR_KEYS):
            v = 4824.0 if j % 3 == 0 else 3052.0
            for tt, h in ser[k]:
                if tt <= t + 1e-9:
                    v = h
                else:
                    break
            out.append(max(v, 0.0))
        return np.array(out)

    def tower_steps(self, t0, t1):
        """{key: [(t, drop)]} health drops in (t0, t1]."""
        ser = self.tower_series()
        out = {}
        for k in self.RR_KEYS:
            prev, st = None, []
            for tt, h in ser[k]:
                if prev is not None and t0 < tt <= t1 and h < prev:
                    st.append((round(tt, 3), round(prev - h, 1)))
                prev = h if prev is None or h < prev else prev
            out[k] = st
        return out


def save_jsonl_gz(path, rows):
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def load_jsonl_gz(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]
