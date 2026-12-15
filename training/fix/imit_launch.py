"""Imitation launcher with the delay-model fixes (imit_timing agent, 2026-11-26). Wraps
training/fix/bc_pocket_launch.py (pocket switches unchanged) and patches, in this process only:

  CR_IMIT_INFLIGHT=1  the in-flight view, the same rule as the sim (training/reward.py RewardEnv.inflight_obs) and
                      the live driver (PLAYS.owed): for every play that gets a positive WHEN label at grid row j
                      (decision) and lands at tick tau, the grid rows strictly after j and strictly before tau show
                      it in flight: its cost off the elixir scalar (obs[S] -= cost/10, floor 0) and its hand slot's
                      cost zeroed (obs[S+1+slot] = 0, which the affordability mask reads as blocked). Label
                      feasibility (card in hand, not in flight, elixir >= cost) is checked on that view.
                      Applied AFTER the observation noise (live: the bar is read, then owed costs come off).
  CR_IMIT_BADKEEP=1   a "bad" play (BAD_PLAY flags: tile moved, top-up, forced hand, cooldown, refused) keeps its
                      WHEN positive and its slot when the card is in hand and affordable (in-flight view) at the row;
                      the tile is set to -1, so WHAT and WHERE are not trained on it (bc_train._what_rows needs
                      tile >= 0). Before: one row -1, no positive at all.
  CR_IMIT_AFFORD=1    projected affordability (runs/imit_timing_1126/AFFORD_RULE.txt): label feasibility and the
                      training mask use  cost <= P,  P = min(E_view + G, 10) if E_view > 0 else 0,
                      G = (1/28) * MULT * 13 ticks, MULT = obs[EXTRA+9] * 3 (= engine schedule at the row tick).
                      E_view is the elixir after the in-flight view (needs CR_IMIT_INFLIGHT=1 for the same rule as
                      the runtimes). net.affordability_mask is patched in THIS process only.
  CR_IMIT_POSTDIV_W=w (optional, 0 < w <= 1) not implemented here.

With neither set this is bc_pocket_launch.py unchanged. Writes runs/bc3/NAME/imit_fix.json.
Spawn children import this file as __mp_main__: everything runs under the __main__ guard."""
import os
import runpy
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root (training/fix/..)
FIX = os.path.join(REPO, "training", "fix")


AFF_REGEN, AFF_DMIN = 1.0 / 28.0, 13      # gen2_j GameManager::ELIXIR_REGEN_RATE = 1/28 per tick


def afford_P(e_view, mult):
    """AFFORD_RULE.txt section 1 (scalar)."""
    return min(e_view + AFF_REGEN * mult * AFF_DMIN, 10.0) if e_view > 0 else 0.0


def build_targets_fixed(rows, eps, lead, interval, cost, stats=None, inflight=True, badkeep=True, afford=False):
    import numpy as np
    from collections import Counter
    from training import bc_train as B
    from training import bcdata2 as D
    n = len(rows)
    L, Dt = int(lead), int(interval)
    st = stats if stats is not None else Counter()
    T = {"when": np.full(n, -1, np.int8), "w_slot": np.full(n, -1, np.int8),
         "w_tile": np.full(n, -1, np.int16), "w_dt": np.zeros(n, np.int16),
         "u_dt": np.full(n, B.NO_DT, np.int16), "u_slot": np.full(n, -1, np.int8),
         "u_tile": np.full(n, -1, np.int16), "ab": np.full((n, 2), -1, np.int8),
         "if_de": np.zeros(n, np.int16), "if_sl": np.zeros(n, np.int8)}
    tick_a = rows["tick"].astype(np.int64)
    kind_a, flags_a = rows["kind"].astype(np.int64), rows["flags"].astype(np.int64)
    hand_a, elix_a = rows["hand"].astype(np.int64), rows["elixir"].astype(np.float64)
    card_a, slot_a, tile_a = (rows[k].astype(np.int64) for k in ("card", "slot", "tile"))
    abil_a, rdy_a = rows["ability"].astype(np.int64), rows["ab_ready"].astype(np.int64)
    if afford:
        from training import common as C
        mult_of = {}
    for e in range(len(eps)):
        r0, nr = int(eps["row0"][e]), int(eps["nrows"][e])
        if nr == 0:
            continue
        sl = slice(r0, r0 + nr)
        tick, kind, flags, hand = tick_a[sl], kind_a[sl], flags_a[sl], hand_a[sl]
        is_play = (kind & D.K_PLAY) != 0
        grid = np.nonzero((kind & D.K_GRID) != 0)[0]
        gt = tick[grid]
        when = np.where((flags[grid] & D.F_PENDING) != 0, -1, 0).astype(np.int8)
        w_slot = np.full(len(grid), -1, np.int8)
        w_tile = np.full(len(grid), -1, np.int16)
        w_dt = np.zeros(len(grid), np.int16)
        taken = np.zeros(len(grid), bool)
        if_de = np.zeros(len(grid), np.float64)          # in-flight elixir per grid row
        if_cards = [[] for _ in range(len(grid))]          # in-flight card ids per grid row
        plays = np.nonzero(is_play)[0]
        for pi in plays:
            if not len(grid):
                break
            tau, card = int(tick[pi]), int(card_a[r0 + pi])
            bad = (int(flags[pi]) & D.BAD_PLAY) != 0 or card < 0
            nat = j = max(int(np.searchsorted(gt, tau - L, side="right")) - 1, 0)
            if gt[nat] > tau:
                st["play_before_grid"] += 1
                continue
            st["plays"] += 1
            placed = False
            while j < len(grid) and gt[j] <= tau:
                if not taken[j]:
                    gi = grid[j]
                    s = np.nonzero(hand[gi] == card)[0] if card >= 0 else []
                    el = elix_a[r0 + gi] - (if_de[j] if inflight else 0.0)
                    flying = inflight and card in if_cards[j]
                    if afford:
                        t_ = int(gt[j])
                        if t_ not in mult_of:
                            mult_of[t_] = float(C.E.elixir_multiplier_at_tick(t_))
                        el_ok = afford_P(max(0.0, el), mult_of[t_]) + 1e-4 >= cost[card]
                        if el_ok and el + 1e-4 < cost[card]:
                            st["play_afford_projected"] += 1
                    else:
                        el_ok = el + 1e-4 >= cost[card]
                    feas = len(s) and not flying and el_ok
                    if bad:
                        if badkeep and feas:
                            when[j], taken[j], placed = 1, True, True
                            w_slot[j], w_tile[j], w_dt[j] = s[0], -1, tau - gt[j]
                            st["play_bad_kept"] += 1
                        else:
                            when[j], taken[j], placed = -1, True, True
                            st["play_bad"] += 1
                        if placed and when[j] == 1 and inflight:
                            k = np.nonzero((gt > gt[j]) & (gt < tau))[0]
                            if_de[k] += cost[card]
                            for q in k:
                                if_cards[q].append(card)
                        break
                    if feas:
                        when[j], taken[j], placed = 1, True, True
                        w_slot[j], w_tile[j], w_dt[j] = s[0], tile_a[r0 + pi], tau - gt[j]
                        st["play_assigned" if j == nat else "play_moved"] += 1
                        if inflight:
                            k = np.nonzero((gt > gt[j]) & (gt < tau))[0]
                            if_de[k] += cost[card]
                            for q in k:
                                if_cards[q].append(card)
                        break
                j += 1
            if not placed:
                st["play_lost_taken" if taken[nat] else "play_lost_infeasible"] += 1
                if when[nat] == 0:
                    when[nat] = -1
        T["when"][r0 + grid] = when
        T["w_slot"][r0 + grid] = w_slot
        T["w_tile"][r0 + grid] = w_tile
        T["w_dt"][r0 + grid] = w_dt
        if inflight:
            st["rows_inflight"] += int((if_de > 0).sum())
            T["if_de"][r0 + grid] = np.round(if_de * 10).astype(np.int16)
            bits = np.zeros(len(grid), np.int8)
            for q in np.nonzero(if_de > 0)[0]:
                h = hand[grid[q]]
                for c in if_cards[q]:
                    ss = np.nonzero(h == c)[0]
                    if len(ss):
                        bits[q] |= np.int8(1 << int(ss[0]))
            T["if_sl"][r0 + grid] = bits
        if len(plays):                               # the next play at or after each row (unchanged)
            pos = np.searchsorted(plays, np.arange(nr), side="left")
            has = pos < len(plays)
            up = plays[np.minimum(pos, len(plays) - 1)]
            u_card, u_slot = card_a[r0 + up], slot_a[r0 + up]
            ok = has & ((flags[up] & D.BAD_PLAY) == 0) & (u_slot >= 0) & (u_slot < hand.shape[1])
            ok &= hand[np.arange(nr), np.clip(u_slot, 0, hand.shape[1] - 1)] == u_card
            T["u_dt"][sl] = np.where(has, np.minimum(tick[up] - tick, B.NO_DT - 1), B.NO_DT)
            T["u_slot"][sl] = np.where(ok, u_slot, -1)
            T["u_tile"][sl] = np.where(ok, tile_a[r0 + up], -1)

        rdy = rdy_a[sl]                              # abilities (unchanged)
        ab = np.full((nr, 2), -1, np.int8)
        for b in (0, 1):
            ready = ((rdy >> b) & 1) != 0
            ab[grid[ready[grid]], b] = 0
            for ai in np.nonzero(((kind & D.K_ABILITY) != 0) & (((abil_a[sl] >> b) & 1) != 0))[0]:
                if not len(grid):
                    break
                tau = int(tick[ai])
                j = max(int(np.searchsorted(gt, tau - L, side="right")) - 1, 0)
                while j < len(grid) and gt[j] <= tau:
                    if ab[grid[j], b] == 0:
                        ab[grid[j], b] = 1
                        st["ability_assigned"] += 1
                        break
                    j += 1
                else:
                    st["ability_lost"] += 1
        T["ab"][sl] = ab
    return T


def apply_inflight(batch):
    """obs in-flight view from t_if_de / t_if_sl (then removed from the batch)."""
    import torch
    from training import common as C
    de = batch.pop("t_if_de", None)
    bits = batch.pop("t_if_sl", None)
    if de is None:
        return batch
    S = int(C.SPATIAL_SIZE)
    obs = batch["obs"]
    m = de > 0
    if bool(m.any()):
        obs[:, S] = torch.where(m, (obs[:, S] - de.to(obs.dtype) / 100.0).clamp(min=0.0), obs[:, S])
        for k in range(4):
            hit = ((bits >> k) & 1) > 0
            obs[:, S + 1 + k] = torch.where(hit, torch.zeros_like(obs[:, S + 1 + k]), obs[:, S + 1 + k])
    batch["obs"] = obs
    return batch


def afford_mask(self, obs):
    """net.affordability_mask with the AFFORD_RULE.txt P rule (same shape and no-op column)."""
    import torch
    from training import common as C
    sc = obs[:, self.spatial_size:]
    e = sc[:, 0:1] * 10.0
    mult = obs[:, C.EXTRA + 9:C.EXTRA + 10] * float(C.MAX_ELIXIR_MULT)
    P = torch.where(e > 0, torch.clamp(e + AFF_REGEN * AFF_DMIN * mult, max=10.0), torch.zeros_like(e))
    costs = sc[:, 1:1 + self.hand_size]
    playable = (costs > 0.0) & (costs <= P / 10.0 + 1e-6)
    noop = torch.ones(obs.shape[0], 1, dtype=torch.bool, device=obs.device)
    return torch.cat([playable, noop], dim=1)


def install(inflight, badkeep, afford=False):
    import functools
    from training import bc_train as B
    from training import bcdata2 as D
    orig_bt = B.build_targets
    B.build_targets = functools.partial(build_targets_fixed, inflight=inflight, badkeep=badkeep, afford=afford)
    if afford:
        from python_ai.models import net as N
        N.MicroRoyaleNet.affordability_mask = afford_mask
    B.build_targets.__doc__ = orig_bt.__doc__
    if inflight:
        _tb = D.BCLoader.to_batch

        def to_batch(self, p):
            return apply_inflight(_tb(self, p))

        D.BCLoader.to_batch = to_batch


def _bc_main_hook(inflight, badkeep, afford=False):
    """Write the sidecar next to the model."""
    import json
    import time
    argv = sys.argv[1:]
    name = argv[argv.index("--name") + 1] if "--name" in argv else None
    if name:
        d = os.path.join(REPO, "runs/bc3", name)
        os.makedirs(d, exist_ok=True)
        json.dump({"inflight": int(inflight), "badkeep": int(badkeep), "afford": int(afford), "launcher": os.path.abspath(__file__),
                   "date": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": argv}, open(os.path.join(d, "imit_fix.json"), "w"),
                  indent=1)


if __name__ == "__main__":
    sys.path[:0] = [FIX, REPO]
    os.chdir(REPO)
    inflight = os.environ.get("CR_IMIT_INFLIGHT", "0") == "1"
    badkeep = os.environ.get("CR_IMIT_BADKEEP", "0") == "1"
    afford = os.environ.get("CR_IMIT_AFFORD", "0") == "1"
    if inflight or badkeep or afford:
        install(inflight, badkeep, afford)
        _bc_main_hook(inflight, badkeep, afford)
    print(f"imit_launch: inflight {inflight} badkeep {badkeep} afford {afford}", flush=True)
    runpy.run_path(os.path.join(FIX, "bc_pocket_launch.py"), run_name="__main__")
