"""Process-wide training switches, so spawn workers (AsyncVectorEnv, bc_train noise pool) get the same
patches as the main process. Active only when this folder is on PYTHONPATH and a switch is set:

  CR_POCKET_MASK=1     after python_ai.models.net is imported, pocket_mask.install(): every NetV3 /
                       MicroRoyaleNet in the process opens the dead enemy lane's pocket. Only for nets
                       whose imitation data had the pocket labels.
  CR_POCKET_TEACHER=1  after python_ai.opponents.teacher is imported, UtilityTeacher._cells_for also
                       offers pocket cells of the dead lane's half: two for a bridge-crossing win condition,
                       one for a plain troop with no threat to answer.
     CR_POCKET_TEACHER_TILES=people (default): the cells are drawn (teacher rng, distinct) from people's
                       pocket cells by card kind (teacher_tiles/people_cells.json);
     CR_POCKET_TEACHER_TILES=centre: fixed cells (column 4, rows 22/18 win condition, 20 troop).
                       The teacher still filters every candidate with is_valid_placement and scores it by
                       simulation, so a closed pocket is never played.
  CR_AFFORD_LEAD=1     projected-affordability mask on every net and landing retry in the act delay
                       (afford_lead.py); CR_AFFORD_COUNT=<dir> runs the landing diagnostic only.
  CR_IMIT_FIX=a,b,c,d  imitation label fixes (inflight, badkeep, afford, badwhat as 0/1) in the PPO
                       cloning pull, patched as imit_launch.py / imit_launch_bw.py do in imitation.

With no switch set (or this folder not on PYTHONPATH) nothing is imported or patched.
"""
import os
import sys

_FIX = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MASK = os.environ.get("CR_POCKET_MASK", "0") == "1"
_TEACH = os.environ.get("CR_POCKET_TEACHER", "0") == "1"
_TILES = os.environ.get("CR_POCKET_TEACHER_TILES", "people")
_PEOPLE = os.path.join(_FIX, "teacher_tiles", "people_cells.json")

POCKET_ROWS_HOG = (22.0, 18.0)
POCKET_ROW_TROOP = 20.0
LANE_X = (4.0, 13.0)            # centre column of the left / right half's pocket (cols 0-8 / 9-17)


def _after_net(mod):
    if _FIX not in sys.path:
        sys.path.insert(0, _FIX)
    import pocket_mask
    pocket_mask.install()


def _dead_enemy_lanes(obs):
    """[0 and/or 1] for LEFT/RIGHT enemy princess dead, from the seat's own-frame observation."""
    import numpy as np
    import clash_royale_env as E
    H, W = int(E.ClashRoyaleEnv.BOARD_HEIGHT), int(E.ClashRoyaleEnv.BOARD_WIDTH)
    o = np.asarray(obs, np.float32).reshape(-1)
    y = int(E.arena_princess_y(1))
    out = []
    for k, x in enumerate((int(E.ARENA_LEFT_LANE_X), int(E.ARENA_RIGHT_LANE_X))):
        if o[7 * H * W + y * W + x] <= 0.0:
            out.append(k)
    return out


def _after_teacher(mod):
    T = mod.UtilityTeacher
    if getattr(T, "_pocket_patched", False):
        return
    orig = T._cells_for
    E = mod.E
    if _TILES not in ("people", "centre"):
        raise SystemExit(f"CR_POCKET_TEACHER_TILES={_TILES!r}: people or centre")
    if _TILES == "people":
        import json
        import numpy as np
        pc = json.load(open(_PEOPLE))
        dist = {k: (np.array([[c[0], c[1]] for c in pc[k]], float), np.array([c[2] for c in pc[k]], float))
                for k in ("wincon", "troop")}
        for k in dist:
            dist[k] = (dist[k][0], dist[k][1] / dist[k][1].sum())

    def _people(self, kind, lane, n):
        cells, p = dist[kind]
        idx = self.rng.choice(len(p), size=min(n, len(p)), replace=False, p=p)
        return [(float(cells[i, 0]) if lane == 0 else float(17 - cells[i, 0]), float(cells[i, 1])) for i in idx]

    def _cells_for(self, role, card_id, obs):
        cells = orig(self, role, card_id, obs)
        dead = _dead_enemy_lanes(obs)
        if not dead:
            return cells
        info = E.get_card_info(card_id)
        if info["is_spell"] or info["is_building"] or info.get("deploy_anywhere", False):
            return cells
        extra = []
        if role == "wincon" and self.wincon_mode != "cycle":
            extra = ([c for k in dead for c in _people(self, "wincon", k, 2)] if _TILES == "people"
                     else [(LANE_X[k], r) for k in dead for r in POCKET_ROWS_HOG])
        elif role not in ("spell", "building") and self._deepest_threat(obs)[0] is None:
            extra = ([c for k in dead for c in _people(self, "troop", k, 1)] if _TILES == "people"
                     else [(LANE_X[k], POCKET_ROW_TROOP) for k in dead])
        return list(cells) + extra

    T._cells_for = _cells_for
    T._pocket_patched = True


_HOOKS = {}
if _MASK:
    _HOOKS["python_ai.models.net"] = _after_net
if _TEACH:
    _HOOKS["python_ai.opponents.teacher"] = _after_teacher

_AFF = os.environ.get("CR_AFFORD_LEAD", "0") == "1"
_AFFC = bool(os.environ.get("CR_AFFORD_COUNT", ""))


def _afford():
    if _FIX not in sys.path:
        sys.path.insert(0, _FIX)
    import afford_lead
    return afford_lead


def _chain(name, fn):
    prev = _HOOKS.get(name)
    _HOOKS[name] = fn if prev is None else (lambda mod, _p=prev, _f=fn: (_p(mod), _f(mod)))


if _AFF:
    _chain("python_ai.models.net", lambda mod: _afford().install_mask())
    _chain("training.pool_env", lambda mod: _afford().patch_pool_env(mod))
if _AFF or _AFFC:
    _chain("training.reward", lambda mod: _afford().patch_reward(mod))

# CR_IMIT_FIX patches bc_train.build_targets (the label rule ppo_pool's Targets calls), BCLoader.to_batch
# (in-flight view) and, with badwhat, forward_losses. The net's affordability mask belongs to CR_AFFORD_LEAD.
_IMITFIX = os.environ.get("CR_IMIT_FIX", "")
_IMIT_BUILD = _FIX                # holds imit_launch.py, imit_launch_bw.py
IMITFIX_STATE = {}


def _load_file(modname, path):
    import importlib.util
    if modname in sys.modules:
        return sys.modules[modname]
    spec = importlib.util.spec_from_file_location(modname, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[modname] = m
    spec.loader.exec_module(m)
    return m


def _after_bc_train(B):
    import functools
    bits = [int(x) for x in _IMITFIX.split(",")]
    if len(bits) != 4 or any(b not in (0, 1) for b in bits):
        raise SystemExit(f"CR_IMIT_FIX={_IMITFIX!r}: want four 0/1 digits inflight,badkeep,afford,badwhat")
    inflight, badkeep, afford, badwhat = bits
    if afford and os.environ.get("CR_AFFORD_LEAD", "0") != "1":
        raise SystemExit("CR_IMIT_FIX afford=1 needs CR_AFFORD_LEAD=1 (the same P rule in the mask)")
    if badwhat and not badkeep:
        raise SystemExit("CR_IMIT_FIX badwhat=1 needs badkeep=1")
    if getattr(B, "_imitfix_patched", False):
        return
    IL = _load_file("_cr_imit_launch", _IMIT_BUILD + "/imit_launch.py")
    B.build_targets = functools.partial(IL.build_targets_fixed, inflight=bool(inflight), badkeep=bool(badkeep),
                                        afford=bool(afford))
    if inflight:
        from training import bcdata2 as D
        _tb = D.BCLoader.to_batch
        D.BCLoader.to_batch = lambda self, p, _tb=_tb: IL.apply_inflight(_tb(self, p))
    if badwhat:
        BW = _load_file("_cr_imit_launch_bw", _IMIT_BUILD + "/imit_launch_bw.py")
        B.forward_losses = BW.make_forward_losses(B.forward_losses, B, log_every=0)
    B._imitfix_patched = True
    IMITFIX_STATE.update(inflight=inflight, badkeep=badkeep, afford=afford, badwhat=badwhat)
    print(f"sitecustomize: CR_IMIT_FIX inflight {inflight} badkeep {badkeep} afford {afford} badwhat {badwhat} "
          "(cloning-pull labels as in the imitation run)", flush=True)


if _IMITFIX:
    _chain("training.bc_train", _after_bc_train)

if _HOOKS:
    import importlib.abc
    import importlib.util

    class _PostImport(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in _HOOKS:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(name)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return spec
            loader = spec.loader
            orig_exec = loader.exec_module

            def exec_module(module, _orig=orig_exec, _name=name):
                _orig(module)
                _HOOKS[_name](module)

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _PostImport())
