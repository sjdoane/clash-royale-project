"""Projected affordability (runs/imit_timing_1126/AFFORD_RULE.txt, the single source) - sim side, as a site hook.
DEFAULT OFF; nothing here is imported unless training/fix/site is on PYTHONPATH AND a switch is set.

CR_AFFORD_LEAD=1  (the rule; AFFORD_RULE.txt sections 1 and 3)
  a. Mask: MicroRoyaleNet.affordability_mask (engine net.py:704, inherited by NetV3) becomes
       playable(slot) = cost > 0 and cost <= P + 1e-6,   P = min(E_view + G, 10) if E_view > 0 else 0,
       E_view = obs[S] * 10 (the elixir AFTER the in-flight view), G = (1/28) * (obs[EXTRA+9] * 3) * 13.
     Process-wide (policy, anchor, self-play snapshots, rollout AND update see the same mask), except a network seat
     whose plays skip the act delay (pool_env _NetTeacher with delayable False, i.e. clone.no_delay): it plays at
     its decision tick, no regen window, so it keeps today's mask (otherwise the engine would silently drop it).
  b. Landing: ActuationDelay.pop_due keeps a due entry whose cost exceeds the seat's TRUE bar pending and retries it
     every tick (the real game queues a release that is slightly short), up to WAIT_MAX = 13 ticks after its due tick,
     then gives it up. A card that left the hand takes today's path (dropped, act_dropped). While waiting the card is
     still in flight (slot masked, cost owed in inflight_obs). Counted per episode: info act_afford_wait (entries that
     waited), act_afford_wait_ticks, act_afford_gaveup.
  c. Guard: an env stepping with the hook on must have an act delay with lo >= 13 (DMIN); otherwise RuntimeError.
  The scripted teacher and ghost replays do not use the net mask and are unchanged.

CR_AFFORD_COUNT=<dir>  (diagnostic, independent of CR_AFFORD_LEAD) - for every delayed landing, whether the engine
  really played it (team's elixir_spent rose by the cost) and, if not, why: short (true bar < cost, with the
  shortfall), placement (is_valid_placement false), other (e.g. post-cycle slot cooldown). <dir>/<pid>.json.
"""
import atexit
import json
import os

REGEN = 1.0 / 28.0      # AFFORD_RULE 1 (corrected 10:4x): gen2_j GameManager.h:251 ELIXIR_REGEN_RATE = 1/28 per tick at 1x;
                        # NOT tactics.ELIXIR_REGEN_RATE (old 0.035). Same constant on every side.
DMIN = 13               # ticks, low end of act_delay 13,15,1 (a constant)
WAIT_MAX = 13           # AFFORD_RULE 3b
ON = os.environ.get("CR_AFFORD_LEAD", "0") == "1"
COUNT_DIR = os.environ.get("CR_AFFORD_COUNT", "")

_ORIG = {}
_SEAT_OFF = [0]         # > 0 while a no-delay network seat decides (its mask stays today's)
_SEAT = ["main"]        # CR_AFFORD_COUNT diagnostic: which seat is calling the mask (pool_env kind, else main)


# ---------------------------------------------------------------- a. mask
def _current_layout(net):
    """Only a net on this engine's observation layout (its own EXTRA offset == C.EXTRA) is projected. A gen-1 league
    net behind obs_compat.Gen1Policy (185 card ids, EXTRA 13597) sees an adapted observation where C.EXTRA + 9 is not
    the phase; it was never trained with the rule, so it keeps today's mask (found in rehearsal reh3_afford)."""
    from training import common as C
    try:
        n = getattr(net, "num_card_ids", None)
        ex = net.spatial_size + 1 + net.hand_size * (1 + n) if n is not None else int(C.EXTRA)
    except Exception:
        return False
    return int(ex) == int(C.EXTRA)


def projected_mask(self, obs):
    if _SEAT_OFF[0] or not getattr(self, "afford_lead_enabled", True) or not _current_layout(self):
        if COUNT_DIR:
            _bump("mask_kept", _SEAT[0], int(obs.shape[0]))
        return _ORIG["mask"](self, obs)
    import torch
    from training import common as C
    s = self.spatial_size
    e_view = obs[:, s:s + 1] * 10.0
    mult = obs[:, C.EXTRA + 9:C.EXTRA + 10] * C.MAX_ELIXIR_MULT
    p = torch.where(e_view > 0, torch.clamp(e_view + REGEN * mult * DMIN, max=10.0), torch.zeros_like(e_view))
    costs = obs[:, s + 1:s + 1 + self.hand_size] * 10.0
    playable = (costs > 0.0) & (costs <= p + 1e-6)
    noop = torch.ones(obs.shape[0], 1, dtype=torch.bool, device=obs.device)
    out = torch.cat([playable, noop], dim=1)
    if COUNT_DIR:
        base = _ORIG["mask"](self, obs)
        _bump("mask_proj", _SEAT[0], int(obs.shape[0]))
        _bump("mask_widened", _SEAT[0], int((out & ~base)[:, :-1].any(dim=1).sum()))
        _bump("mask_narrowed", _SEAT[0], int((base & ~out).any(dim=1).sum()))
        _CNT["_calls"] = _CNT.get("_calls", 0) + 1
        if _CNT["_calls"] % 500 == 1:
            _dump()
    return out


def install_mask():
    from python_ai.models.net import MicroRoyaleNet
    from training import common as C
    assert int(C.EXTRA) > int(C.SPATIAL_SIZE)
    if "mask" not in _ORIG:
        _ORIG["mask"] = MicroRoyaleNet.affordability_mask
        MicroRoyaleNet.affordability_mask = projected_mask


def uninstall_mask():
    from python_ai.models.net import MicroRoyaleNet
    if "mask" in _ORIG:
        MicroRoyaleNet.affordability_mask = _ORIG.pop("mask")


def patch_pool_env(mod):
    """A network seat that skips the delay keeps today's mask while it decides."""
    T = mod._NetTeacher
    if getattr(T, "_afford_patched", False):
        return
    orig = T.act

    def act(self, game, obs1):
        prev = _SEAT[0]
        path = str(getattr(getattr(self, "policy", None), "path", "?"))
        _SEAT[0] = ("delay:" if getattr(self, "delayable", True) else "nodelay:") + "/".join(path.split("/")[-3:])
        try:
            if getattr(self, "delayable", True):
                return orig(self, game, obs1)
            _SEAT_OFF[0] += 1
            try:
                return orig(self, game, obs1)
            finally:
                _SEAT_OFF[0] -= 1
        finally:
            _SEAT[0] = prev

    T.act = act
    T._afford_patched = True


# ---------------------------------------------------------------- b. landing + counting
_CNT = {"land": {}, "ok": {}, "short": {}, "short_sum": {}, "placement": {}, "other": {},
        "wait": 0, "wait_ticks": 0, "gaveup": 0, "wait_ok": 0,
        "mask_proj": {}, "mask_kept": {}, "mask_widened": {}, "mask_narrowed": {}, "elixir_min": None, "steps": 0}


def _bump(k, cid, v=1, team=0):
    d = _CNT[k]
    key = str(cid) if team == 0 else f"t1_{cid}"
    d[key] = d.get(key, 0) + v


def _dump():
    if not COUNT_DIR:
        return
    os.makedirs(COUNT_DIR, exist_ok=True)
    tmp = os.path.join(COUNT_DIR, f"{os.getpid()}.json.tmp")
    with open(tmp, "w") as f:
        json.dump(dict(_CNT, pid=os.getpid(), on=ON), f)
    os.replace(tmp, os.path.join(COUNT_DIR, f"{os.getpid()}.json"))


def _cost(cid):
    from training import common as C
    return float(C.E.get_card_info(int(cid))["cost"])


def patch_reward(mod):
    AD, RE = mod.ActuationDelay, mod.RewardEnv
    if getattr(AD, "_afford_patched", False):
        return
    orig_pop, orig_new = AD.pop_due, AD.new_episode

    def new_episode(self):
        orig_new(self)
        self._afford_first = {}
        self.afford_wait = self.afford_wait_ticks = self.afford_gaveup = 0

    def pop_due(self, team, tick):
        env = getattr(self, "_afford_env", None)
        q = self.pending[team]
        if env is None or not (q and q[0][0] <= tick):
            return orig_pop(self, team, tick)
        if not ON:
            e = orig_pop(self, team, tick)
            if COUNT_DIR and e is not None:
                _note_land(self, env, team, e)
            return e
        e = q[0]
        first = self.__dict__.setdefault("_afford_first", {})
        if e[1] not in env._hand(team):                 # left the hand: today's drop path (caller counts it)
            first.pop((team, e[1]), None)
            return q.pop(0)
        cost, bar = _cost(e[1]), float(env.game.get_elixir_for_team(team))
        f0 = first.get((team, e[1]))
        if bar + 1e-6 >= cost:
            q.pop(0)
            if f0 is not None:
                first.pop((team, e[1]))
                _CNT["wait_ok"] += 1
            if COUNT_DIR:
                _note_land(self, env, team, e)
            return e
        if f0 is None:
            f0 = first[(team, e[1])] = int(e[0])
            self.afford_wait = getattr(self, "afford_wait", 0) + 1
            _CNT["wait"] += 1
        if int(tick) - f0 >= WAIT_MAX:
            q.pop(0)
            first.pop((team, e[1]), None)
            self.afford_gaveup = getattr(self, "afford_gaveup", 0) + 1
            _CNT["gaveup"] += 1
            return None
        e[0] = int(tick) + 1
        q.sort(key=lambda r: r[0])
        self.afford_wait_ticks = getattr(self, "afford_wait_ticks", 0) + 1
        _CNT["wait_ticks"] += 1
        return None

    # RewardEnv.step is the one entry for every subclass (GhostEnv overrides _delayed_step, sim2real's mixin calls
    # super().step), so the env binding, the guard and the info keys live here.
    orig_step = RE.step

    def step(self, action, skip_frames=None):
        dl = self._delay
        if dl is None:
            if ON:
                raise RuntimeError("CR_AFFORD_LEAD=1 needs the act delay (the projection assumes >= 13 ticks of regen)")
            return orig_step(self, action, skip_frames)
        if ON and dl.lo < DMIN:
            raise RuntimeError(f"CR_AFFORD_LEAD=1 needs act delay lo >= {DMIN} ticks, got {dl.lo}")
        dl._afford_env = self
        out = orig_step(self, action, skip_frames)
        if ON:
            info = out[4]
            info["act_afford_wait"] = getattr(dl, "afford_wait", 0)
            info["act_afford_wait_ticks"] = getattr(dl, "afford_wait_ticks", 0)
            info["act_afford_gaveup"] = getattr(dl, "afford_gaveup", 0)
        return out

    AD.pop_due, AD.new_episode, RE.step = pop_due, new_episode, step
    AD._afford_patched = True
    if COUNT_DIR:
        _patch_base_step(mod.gym_wrapper.MicroRoyaleEnv)
        atexit.register(_dump)


def _note_land(dl, env, team, e):
    """Remember a landing so the engine step right after can confirm whether it was played."""
    try:
        cid = int(e[1])
        cost, bar = _cost(cid), float(env.game.get_elixir_for_team(team))
        valid = bool(env.game.is_valid_placement(cid, float(e[2]), float(e[3]), team)) if team == 0 else True
        dl.__dict__.setdefault("_afford_land", []).append((team, cid, cost, bar, valid,
                                                           float(env.game.get_elixir_spent(team))))
    except Exception as ex:  # a diagnostic never stops a run
        _err(ex)


_ERR = [False]


def _err(ex):
    if not _ERR[0]:
        _ERR[0] = True
        print(f"afford_lead counter error (once): {ex!r}", flush=True)


def _patch_base_step(B):
    if getattr(B, "_afford_count_patched", False):
        return
    orig = B.step

    def step(self, action, skip_frames=10):
        dl = getattr(self, "_delay", None)
        lands = dl.__dict__.pop("_afford_land", None) if dl is not None else None
        out = orig(self, action, skip_frames)
        try:
            m = min(float(self.game.get_elixir_for_team(0)), float(self.game.get_elixir_for_team(1)))
            _CNT["elixir_min"] = m if _CNT["elixir_min"] is None else min(_CNT["elixir_min"], m)
            _CNT["steps"] += 1
            if m < 0.0 or _CNT["steps"] % 2000 == 0:
                _dump()
        except Exception as ex:
            _err(ex)
        if lands:
            try:
                for team, cid, cost, bar, valid, spent0 in lands:
                    _bump("land", cid, team=team)
                    if float(self.game.get_elixir_spent(team)) - spent0 >= cost - 1e-3:
                        _bump("ok", cid, team=team)
                    elif bar + 1e-6 < cost:
                        _bump("short", cid, team=team)
                        _bump("short_sum", cid, cost - bar, team=team)
                    elif not valid:
                        _bump("placement", cid, team=team)
                    else:
                        _bump("other", cid, team=team)
                # pool workers are terminated without atexit: dump often (small file)
                if sum(_CNT["land"].values()) % 20 == 0 or sum(_CNT["ok"].values()) != sum(_CNT["land"].values()):
                    _dump()
            except Exception as ex:
                _err(ex)
        return out

    B.step = step
    B._afford_count_patched = True
