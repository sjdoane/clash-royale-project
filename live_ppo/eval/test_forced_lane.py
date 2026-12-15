"""live_ppo/forced_lane.py and driver --forced-lane: where a --leak-floor forced play may go.

    .venv/bin/python -m pytest -q live_ppo/eval/test_forced_lane.py

Live 20261127-115232 (runs/live_1127pm/AUDIT.md E17, E29; LIVE_FIXES.md): the leak floor forced
plays into the lane away from the threat. --forced-lane (default off) restricts only the tile of a
forced decision: the threatened lane's half, or behind the King with no threat.

Part 1 (no engine): the rule on synthetic observations with a hand-built Layout of the gen2_l
geometry. Part 2 (skipped without the engine bindings): layout_from_engine() equals that Layout.
Part 3: the driver with the flag off installs nothing (source checks plus the wrapper's
pass-through), so off is bit-identical. Part 4 (skipped without the dumped observations): the 13
forced decisions of 20261127-115232 get the lanes LIVE_FIXES.md reports.
"""
from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "live_ppo")]
import forced_lane as FL  # noqa: E402

DRIVER = REPO / "live_ppo" / "driver.py"
RUN = REPO / "runs" / "live" / "20261127-115232"
DEMO = REPO / "runs" / "live_1127pm" / "forced_lane_demo.json"

# perception/geometry.load_geometry() of build/gen2_l/engine, ARENA_CENTER_X, CH_COUNT 9 -> enemy 10
LAY = FL.Layout(width=18, height=34, center_x=8.5, river_y_end=17.5, king=(8.5, 2.5),
                princess_left=(3.0, 6.0), princess_right=(14.0, 6.0), enemy_count_channel=10)
PLANE = LAY.width * LAY.height
N_CH = 21


def obs_with(*cells, channel=None):
    o = np.zeros(N_CH * PLANE + 1755, np.float32)       # board + v3 tail, as the driver's obs
    c = LAY.enemy_count_channel if channel is None else channel
    for x, y in cells:
        o[c * PLANE + y * LAY.width + x] = 1.0
    return o


def cells(mask):
    ys, xs = np.nonzero(np.asarray(mask).reshape(LAY.height, LAY.width))
    return {(int(x), int(y)) for x, y in zip(xs, ys)}


# ---------------------------------------------------------------- part 1: the rule

def test_no_threat_goes_behind_the_king():
    lane, thr, dist = FL.choose(obs_with(), LAY)
    assert (lane, thr, dist) == ("K", None, None)
    reg = cells(FL.region("K", LAY))
    assert reg == {(x, y) for x in range(5, 13) for y in range(0, 3)}


def test_enemy_towers_and_far_half_are_not_threats():
    o = obs_with((3, 26), (14, 26), (8, 30), (2, 18), (15, 20))   # towers' rows, beyond the river
    assert FL.threats(o, LAY) == []
    assert FL.choose(o, LAY)[0] == "K"


def test_river_row_17_counts_row_18_does_not():
    assert FL.choose(obs_with((4, 17)), LAY)[0] == "L"
    assert FL.choose(obs_with((4, 18)), LAY)[0] == "K"


@pytest.mark.parametrize("x,lane", [(0, "L"), (8, "L"), (9, "R"), (17, "R")])
def test_lane_by_column(x, lane):
    assert FL.choose(obs_with((x, 12)), LAY)[0] == lane


def test_nearest_threat_to_its_own_tower_wins():
    # left threat at the bridge (3, 15): 9 tiles from (3, 6); right threat at (14, 8): 2 tiles
    lane, thr, dist = FL.choose(obs_with((3, 15), (14, 8)), LAY)
    assert (lane, thr, dist) == ("R", (14, 8), 2.0)
    lane, thr, _ = FL.choose(obs_with((3, 7), (14, 15)), LAY)
    assert (lane, thr) == ("L", (3, 7))


def test_tie_goes_left():
    # (3, 10) and (14, 10) are both 4 tiles from their own tower
    assert FL.choose(obs_with((3, 10), (14, 10)), LAY)[:2] == ("L", (3, 10))


def test_other_channels_are_ignored():
    # our own units (count channel 9) and enemy HP planes are not read
    assert FL.choose(obs_with((3, 10), channel=9), LAY)[0] == "K"
    assert FL.choose(obs_with((3, 10), channel=4), LAY)[0] == "K"


def test_lane_regions():
    left, right = cells(FL.region("L", LAY)), cells(FL.region("R", LAY))
    assert left == {(x, y) for x in range(0, 9) for y in range(0, 18)}
    assert right == {(x, y) for x in range(9, 18) for y in range(0, 18)}
    assert not left & right
    with pytest.raises(ValueError):
        FL.region("X", LAY)


def test_restrict_and_fallback_numpy():
    legal = np.zeros(PLANE, bool)
    legal[[0, 5, 300]] = True               # (0, 0), (5, 0), (12, 16)
    m, fb = FL.restrict(legal, FL.region("K", LAY))
    assert not fb and set(np.nonzero(m)[0]) == {5}
    m, fb = FL.restrict(legal, FL.region("R", LAY))
    assert not fb and set(np.nonzero(m)[0]) == {300}
    only_far = np.zeros(PLANE, bool)
    only_far[20 * LAY.width + 3] = True     # a card legal only beyond the river
    m, fb = FL.restrict(only_far, FL.region("L", LAY))
    assert fb and m is only_far


def test_restrict_torch():
    torch = pytest.importorskip("torch")
    legal = torch.zeros(1, PLANE, dtype=torch.bool)
    legal[0, [5, 300]] = True               # (5, 0) left half, (12, 16) right half
    m, fb = FL.restrict(legal, torch.from_numpy(FL.region("L", LAY)).unsqueeze(0))
    assert not fb and m.nonzero()[:, 1].tolist() == [5]
    m, fb = FL.restrict(legal, torch.from_numpy(FL.region("R", LAY)).unsqueeze(0))
    assert not fb and m.nonzero()[:, 1].tolist() == [300]
    far = torch.zeros(1, PLANE, dtype=torch.bool)
    far[0, 20 * LAY.width + 3] = True
    m, fb = FL.restrict(far, torch.from_numpy(FL.region("K", LAY)).unsqueeze(0))
    assert fb and m is far


# ---------------------------------------------------------------- part 2: engine geometry

def test_layout_from_engine_matches():
    eng = Path(os.environ.get("CR_ENGINE") or (REPO / "build" / "gen2_l" / "engine"))
    for p in (eng / "python_ai", eng / "perception", eng):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    pytest.importorskip("clash_royale_env")
    pytest.importorskip("geometry")
    got = FL.layout_from_engine()
    assert got == LAY


# ---------------------------------------------------------------- part 3: off = identical

def _driver_tree():
    return ast.parse(DRIVER.read_text())


def test_flag_is_store_true_default_off():
    for node in ast.walk(_driver_tree()):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument" \
                and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "--forced-lane":
            kw = {k.arg: k.value for k in node.keywords}
            assert isinstance(kw["action"], ast.Constant) and kw["action"].value == "store_true"
            assert "default" not in kw
            return
    pytest.fail("--forced-lane not found in driver.py")


def test_wrapper_installed_only_under_the_flag():
    """The only places that install the wrapper or set FORCED_LANE sit under `if ours.forced_lane:`;
    FORCED_LANE starts None, and decide() touches _FL only when FORCED_LANE is set (its finally
    resets _FL["region"] to None, its default)."""
    tree = _driver_tree()
    parents = {}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            parents[ch] = node

    def guarded(node, test_src):
        p = parents.get(node)
        while p is not None:
            if isinstance(p, ast.If) and test_src in ast.unparse(p.test):
                return True
            p = parents.get(p)
        return False

    module_level = [n for n in tree.body if isinstance(n, ast.Assign)
                    and any(getattr(t, "id", None) == "FORCED_LANE" for t in n.targets)]
    assert len(module_level) == 1 and isinstance(module_level[0].value, ast.Constant) \
        and module_level[0].value.value is None
    installs = sets = region_sets = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_ForcedLaneLegal":
            installs += 1
            assert guarded(node, "ours.forced_lane")
        if isinstance(node, ast.Assign) and node not in module_level:
            for t in node.targets:
                if getattr(t, "id", None) == "FORCED_LANE":
                    sets += 1
                    assert guarded(node, "ours.forced_lane")
                src = ast.unparse(t)
                if src == "_FL['region']" and not (isinstance(node.value, ast.Constant) and node.value.value is None):
                    region_sets += 1
                    assert guarded(node, "FORCED_LANE is not None")
    assert installs == 1 and sets == 1 and region_sets == 1


def test_wrapper_passes_through_without_a_region():
    """_ForcedLaneLegal, lifted from driver.py: with _FL['region'] None (always, flag off) get()
    returns the inner mask object itself."""
    torch = pytest.importorskip("torch")
    tree = _driver_tree()
    src = [ast.unparse(n) for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_ForcedLaneLegal"]
    ns = {"forced_lane": FL, "_FL": {"region": None, "info": None}}
    exec(src[0], ns)  # noqa: S102  (our own source, the class body only)
    inner = {1: torch.ones(1, PLANE, dtype=torch.bool), 2: torch.zeros(1, PLANE, dtype=torch.bool)}
    w = ns["_ForcedLaneLegal"](inner)
    assert w.get(1) is inner[1] and w.get(2) is inner[2] and w.get(99) is None
    # with a region set, the drawn card's cells are cut to it and the info is filled
    ns["_FL"]["region"] = torch.from_numpy(FL.region("K", LAY)).unsqueeze(0)
    ns["_FL"]["info"] = {"fallback": None, "cells_left": None}
    m = w.get(1)
    assert int(m.sum()) == 24 and ns["_FL"]["info"] == {"fallback": False, "cells_left": 24}
    assert w.get(2) is inner[2] and ns["_FL"]["info"]["fallback"] is True


# ---------------------------------------------------------------- part 4: the recorded decisions

def test_recorded_forced_decisions():
    if not (RUN / "obs.f32").exists() or not DEMO.exists():
        pytest.skip("recorded observations or the demo summary missing")
    rows = [json.loads(line) for line in open(RUN / "perception.jsonl")]
    obs = np.memmap(RUN / "obs.f32", dtype=np.float32, mode="r").reshape(len(rows), -1)
    want = {d["frame"]: d["lane"] for d in json.loads(DEMO.read_text())}
    got = {}
    for i, r in enumerate(rows):
        if (r.get("v3") or {}).get("forced_play"):
            got[r["frame"]] = FL.choose(obs[i], LAY)[0]
    assert got == want
    assert got[8450] == "L" and got[13694] == "K"        # E17 (Ice Golem), E29 (Log)
