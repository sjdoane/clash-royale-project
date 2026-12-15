"""Pocket placement for the policy's WHERE mask. DEFAULT OFF.

Why: the engine opens the "pocket" (bridge of the lane + rows 18-22 of that
half, team-0 frame rows 16-22) once an ENEMY Princess Tower dies
(GameManager.h:522-551), but MicroRoyaleNet.placement_mask (python_ai/models/
net.py:966-1028) is built once on a fresh board and only follows OUR towers,
and its own-half row rule (net.py:991) closes rows >= 16 for every troop.

What this adds: a (4, num_card_ids+1, cells) table `pocket_add[s]` = cells the
engine accepts after enemy-princess state s (0 none dead, 1 LEFT, 2 RIGHT,
3 both) that it does NOT accept on a fresh board. The new mask is
    old_mask | pocket_add[s, chosen_card]
with s read from the observation (enemy building channel 7 at each enemy
Princess Tower's centre cell; > 0 exactly while the tower is alive, the same
liveness test net.py uses for our own towers on channel 3).

Off == bit-identical: nothing is patched until `install()` / `enable(net)` is
called, and with s == 0 the OR adds an all-False row (tested).

Switch: `maybe_install_from_env()` installs only when CR_POCKET_MASK=1.

Legal-cell table, one parameter (CR_POCKET_TABLE, or install(table=...)):
  "engine"    (default) the engine's own legality (GameManager.h:522-551 inPocket); bit-identical while
              every enemy princess stands.
  "verified"  the table verified against human replays and royalesim (runs/pocket_1126/verify/
              LEGAL_CELLS.json, rule in verify/legal_cells.py): engine legality MINUS the cells real play
              never accepts: bank corners (0,15),(17,15) always and (0,18)/(17,18) with that lane open;
              bridge rows 16-17 only on columns 3 and 14 for troops and Miner type; never for buildings;
              spells unchanged. NOT identical to the engine mask even with all towers up (own-bank corners
              close), so it is for nets trained under it (the rebuilt-data anchor/clone and the restart).
  test_pocket_mask.py::test_verified_matches_legal_cells checks it equals LEGAL_CELLS.json cell for cell.

Frame: the table is probed for team 0; every net caller feeds a team-0-frame
observation (team 1's observation is mirrored by the engine), so a clone
opponent with the patch would open OUR pocket correctly when OUR towers die
-- from its own mirrored view, our towers are its "enemy" towers.

No weights or checkpoint layout change: the tables are non-persistent buffers
like the engine's own legality tables, so a checkpoint saved with the patch on
loads identically with it off.
"""
from __future__ import annotations

import os

import torch

ENEMY_BUILDING_CHANNEL = 7          # ClashEnv.h:332: (isAlly ? 0 : 4) + building offset 3
_ORIG_MASK = None                    # MicroRoyaleNet.placement_mask before install()
_TABLE_CACHE = {}                    # (num_card_ids, rows, width) -> bool tensor
TABLE = "engine"                     # "engine" | "verified" (see docstring); set by install()
_BANK_CORNERS_OWN = ((0, 15), (17, 15))
_BANK_CORNERS_ENEMY = ((0, 18), (17, 18))   # (0,18) needs LEFT open, (17,18) RIGHT open


def card_kind(cid):
    """'spell' | 'building' | 'miner_type' | 'troop' (verify/legal_cells.py's classes)."""
    info = _engine().get_card_info(int(cid))
    if info["is_spell"]:
        return "spell"
    if info["is_building"]:
        return "building"
    if info.get("deploy_anywhere", False):
        return "miner_type"
    return "troop"


def verified_closed(kind, x, y):
    """verify/legal_cells.py closed(): cells the engine accepts and real play does not."""
    if kind in ("troop", "building", "miner_type") and (x, y) in _BANK_CORNERS_OWN + _BANK_CORNERS_ENEMY:
        return True
    if kind == "troop" and y in (16, 17) and x in (2, 15):
        return True
    if kind == "miner_type" and y in (16, 17) and x not in (3, 14):
        return True
    if kind == "building" and y in (16, 17):
        return True
    return False


def build_closed(num_card_ids, rows, width):
    """(num_card_ids + 1, rows*width) bool: cells the verified table closes for each card (any tower state;
    a closed cell the engine also refuses is a no-op)."""
    key = ("closed", num_card_ids, rows, width)
    if key in _TABLE_CACHE:
        return _TABLE_CACHE[key]
    from python_ai.models.net import _registered_card_ids
    out = torch.zeros(num_card_ids + 1, rows * width, dtype=torch.bool)
    for cid in sorted(set(_registered_card_ids(num_card_ids))):
        k = card_kind(cid)
        if k == "spell":
            continue
        for y in range(rows):
            for x in range(width):
                if verified_closed(k, x, y):
                    out[cid, y * width + x] = True
    _TABLE_CACHE[key] = out
    return out


def _engine():
    import clash_royale_env as _env
    return _env


def enemy_princess_centres():
    """[(x, y)] of team 1's LEFT and RIGHT Princess Towers in team-0 cells."""
    e = _engine()
    y = int(e.arena_princess_y(1))
    return [(int(e.ARENA_LEFT_LANE_X), y), (int(e.ARENA_RIGHT_LANE_X), y)]


def build_pocket_add(num_card_ids, rows, width, row_window=None):
    """(4, num_card_ids + 1, rows*width) bool: cells opened by each enemy-tower state.

    row_window=(lo, hi) limits probing to rows lo..hi-1 (the test proves the
    default full board and the window used in practice agree)."""
    key = (num_card_ids, rows, width, row_window)
    if key in _TABLE_CACHE:
        return _TABLE_CACHE[key]
    from python_ai.models.net import _registered_card_ids
    e = _engine()
    deck = [10, 1, 41, 25, 7, 2, 6, 5]           # same probe deck as net.py:126
    known = sorted(set(_registered_card_ids(num_card_ids)))
    lo, hi = row_window if row_window else (0, rows)
    cells = [(y, x) for y in range(lo, hi) for x in range(width)]

    def legal(state):
        g = e.ClashRoyaleEnv(deck, deck, 20000)
        g.reset()
        for slot_i in (0, 1):
            if state & (1 << slot_i):
                if not g.destroy_tower(1, slot_i + 1):     # slots 1=LEFT, 2=RIGHT
                    raise RuntimeError(f"destroy_tower(1, {slot_i + 1}) refused")
        t = torch.zeros(num_card_ids + 1, rows * width, dtype=torch.bool)
        for cid in known:
            for y, x in cells:
                if g.is_valid_placement(cid, float(x), float(y), 0):
                    t[cid, y * width + x] = True
        return t

    base = legal(0)
    out = torch.zeros(4, num_card_ids + 1, rows * width, dtype=torch.bool)
    for s in (1, 2, 3):
        out[s] = legal(s) & ~base
    _TABLE_CACHE[key] = out
    return out


def _enemy_state(self, obs):
    """(B,) long: 1*LEFT_dead + 2*RIGHT_dead from the enemy building channel."""
    hw = self.board_height * self.board_width
    flat = [ENEMY_BUILDING_CHANNEL * hw + y * self.board_width + x
            for x, y in enemy_princess_centres()]
    dead_l = (obs[:, flat[0]] <= 0.0).long()
    dead_r = (obs[:, flat[1]] <= 0.0).long()
    return dead_l + 2 * dead_r


def _chosen_card_id(self, obs, card_idx, n_rows):
    """Card id of the chosen slot; no-op / empty slot -> the permissive last row
    (n_rows - 1), exactly as net.py:1000-1012."""
    batch = obs.shape[0]
    scalar_obs = obs[:, self.spatial_size:]
    onehot_start = 1 + self.hand_size
    onehots = scalar_obs[:, onehot_start:onehot_start + self.hand_size * self.num_card_ids]
    onehots = onehots.view(batch, self.hand_size, self.num_card_ids)
    slot_ids = onehots.argmax(dim=-1)
    slot_empty = onehots.sum(dim=-1) <= 0.0
    slot_ids = torch.where(slot_empty, torch.full_like(slot_ids, -1), slot_ids)
    noop = torch.full((batch, 1), -1, device=obs.device, dtype=slot_ids.dtype)
    slot_ids = torch.cat([slot_ids, noop], dim=1)
    chosen = slot_ids.gather(1, card_idx.view(-1, 1)).squeeze(1)
    return torch.where(chosen < 0, torch.full_like(chosen, n_rows - 1), chosen)


def _pocket_table(self):
    t = getattr(self, "_pocket_add", None)
    if t is None:
        t = build_pocket_add(self.num_card_ids, self.placement_rows, self.board_width)
        # plain attribute, not a buffer: never enters state_dict
        object.__setattr__(self, "_pocket_add", t)
    return t


_OVERRIDE = None                     # (B,) long landing-state bits for the NEXT mask call (bc_pocket_launch)


def set_landing_override(state):
    """One-shot: OR these enemy-tower bits (1 LEFT, 2 RIGHT dead) into the state of the next mask call whose
    batch size matches. Used only by bc_pocket_launch CR_POCKET_WHERE_AT_LANDING=1 (the L0 clone)."""
    global _OVERRIDE
    _OVERRIDE = state


def pocket_placement_mask(self, obs, card_idx):
    """The engine mask, plus the pocket cells the engine accepts now (minus the verified closures)."""
    global _OVERRIDE
    mask = _ORIG_MASK(self, obs, card_idx)
    if not getattr(self, "pocket_enabled", True):
        return mask
    table = _pocket_table(self)
    if table.device != obs.device:
        table = table.to(obs.device)
        object.__setattr__(self, "_pocket_add", table)
    state = _enemy_state(self, obs)
    if _OVERRIDE is not None and _OVERRIDE.shape[0] == state.shape[0]:
        state = state | _OVERRIDE.to(state.device)
        _OVERRIDE = None
    cid = None
    if bool((state > 0).any()):
        cid = _chosen_card_id(self, obs, card_idx, table.shape[1])
        # the no-op's permissive row stays all-True already; pocket_add's last row is False
        mask = mask | table[state, cid]
    elif TABLE == "engine":
        return mask                                # fast path, identical tensor
    if TABLE == "verified":
        closed = getattr(self, "_pocket_closed", None)
        if closed is None or closed.device != obs.device:
            closed = build_closed(self.num_card_ids, self.placement_rows, self.board_width).to(obs.device)
            object.__setattr__(self, "_pocket_closed", closed)
        if cid is None:
            # n_rows = card-id rows (num_card_ids + 1), NOT the cell count: the no-op / empty slot maps to the last,
            # all-False row (fixed 2026-11-26; closed.shape[1] sent the no-op to 611 of 196 rows: IndexError)
            cid = _chosen_card_id(self, obs, card_idx, closed.shape[0])
        assert closed.shape[0] == table.shape[1], (closed.shape, table.shape)
        mask = mask & ~closed[cid]
        if _COV_DIR:
            _cov_add(self, state, cid, closed.shape[0])
    return mask


# Default-off coverage counter for the end-to-end tests (CR_POCKET_COVERAGE=<dir>): counts verified-branch mask calls by
# (enemy tower state 0-3, chosen card id; no-op = n_rows-1) and writes <dir>/<pid>.json every 50 calls and at exit.
_COV_DIR = os.environ.get("CR_POCKET_COVERAGE", "")
_COV = {}
_COV_NETS = {}
_COV_META = {"calls": 0, "n_rows": None}


def _cov_add(net, state, cid, n_rows):
    try:                                  # a diagnostic counter must never stop a trainer (MPS has no float64)
        _cov_add_inner(net, state, cid, n_rows)
    except Exception as e:                # noqa: BLE001
        if not _COV_META.get("err"):
            _COV_META["err"] = repr(e)[:300]
            print(f"pocket_mask coverage counter error (counting off for this call): {e!r}", flush=True)


def _cov_add_inner(net, state, cid, n_rows):
    tag = _COV_NETS.get(id(net))
    if tag is None:                       # fingerprint: sum of |first parameter|, matches the checkpoint's tensor
        p0 = next(iter(net.state_dict().values()))
        tag = _COV_NETS[id(net)] = f"{float(p0.detach().cpu().abs().double().sum()):.6g}"
    d = _COV.setdefault(tag, {})
    for v in (state.long().cpu() * 100000 + cid.long().cpu()).tolist():
        d[v] = d.get(v, 0) + 1
    _COV_META["calls"] += 1
    _COV_META["n_rows"] = n_rows
    if _COV_META["calls"] % 50 == 1:
        _cov_dump()


def _cov_dump():
    import json
    if not _COV_DIR or not _COV:
        return
    os.makedirs(_COV_DIR, exist_ok=True)
    out = dict(_COV_META, pid=os.getpid(), nets={t: [[v // 100000, v % 100000, c] for v, c in d.items()] for t, d in _COV.items()})
    tmp = os.path.join(_COV_DIR, f"{os.getpid()}.json.tmp")
    with open(tmp, "w") as f:
        json.dump(out, f)
    os.replace(tmp, os.path.join(_COV_DIR, f"{os.getpid()}.json"))


if _COV_DIR:
    import atexit
    atexit.register(_cov_dump)


def install(table=None):
    """Patch MicroRoyaleNet.placement_mask for every net in this process
    (forked workers inherit it). Idempotent. table: "engine" | "verified" (default CR_POCKET_TABLE or engine)."""
    global _ORIG_MASK, TABLE
    t = table or os.environ.get("CR_POCKET_TABLE", "engine")
    if t not in ("engine", "verified"):
        raise ValueError(f"CR_POCKET_TABLE {t!r}")
    TABLE = t
    from python_ai.models.net import MicroRoyaleNet
    if _ORIG_MASK is None:
        _ORIG_MASK = MicroRoyaleNet.placement_mask
        MicroRoyaleNet.placement_mask = pocket_placement_mask


def uninstall():
    global _ORIG_MASK, TABLE
    TABLE = "engine"
    from python_ai.models.net import MicroRoyaleNet
    if _ORIG_MASK is not None:
        MicroRoyaleNet.placement_mask = _ORIG_MASK
        _ORIG_MASK = None


def set_enabled(net, on):
    """Per-net switch once installed (e.g. pocket for the policy, not the frozen
    anchor or a clone opponent)."""
    object.__setattr__(net, "pocket_enabled", bool(on))
    return net


def installed():
    return _ORIG_MASK is not None


def maybe_install_from_env():
    """Install only when CR_POCKET_MASK=1. Returns whether it installed."""
    if os.environ.get("CR_POCKET_MASK", "0") == "1":
        install()
        return True
    return False
