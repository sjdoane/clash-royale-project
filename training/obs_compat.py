"""Run an older-layout checkpoint on the current engine: observation adapter + loader.

    net, info = obs_compat.load_policy(path)
    net.set_opp_deck(env.current_opp_deck)      # optional, see (4)
    mask = net.affordability_mask(obs)          # the MicroRoyaleNet inference API

Older checkpoints were trained on a 13,977-value observation; the current engine
emits 14,459 values. A flexible load would drop every layer whose shape changed,
so this module builds the network with the old layout, loads the checkpoint
strictly, and translates each current observation into the old layout:

 (1) spatial planes (21 x 34 x 18): copied, except the two building channels
     (3 ours, 7 theirs):
       * Crown Tower cells: the current engine writes hp / that tower's own max;
         the old one wrote hp / 4008 (a full Princess read 2534/4008 = 0.632).
         Adapted value = fraction * (old max / 4008), so the old net sees the
         same fraction of tower health it was trained on.
       * deployed buildings: hp / 4824 now, hp / 4008 before; adapted =
         value * 4824 / 4008, capped at 1 (same hit points -> same value).
     and the Crown Tower cells of the two damage-per-tick planes (15 ours, 16
     theirs): a cell holding exactly the default-level tower value is replaced
     by the old value; anything else is left as written.
 (2) own elixir, 4 hand costs: copied. 4 hand one-hots: the first 185 of 195
     columns (ids 185-194 do not exist in the old layout and cannot be in our hand).
 (3) 10 extra scalars: time, both elixir-spent, elixir phase copied; the six
     tower scalars rescaled as in (1).
 (4) opponent cycle blocks (2 x 195 -> 2 x 185): the current engine folds an
     Evolution or Hero play onto its face card id; the old one lit the deck id.
     With `set_opp_deck(deck)` each Evolution / Hero deck card's entry moves
     back to its own id (when < 185); without it the fold is left in place.
 (5) dropped: the 4 level scalars and the 418 opponent-state values.

Mechanics still differ from the old net's training engine (tower hit points,
elixir phases, match length, card stats, cards >= 176 missing from the cycle
block); nothing here can change that. training/tests/test_obs_compat.py checks
the adapted observation against the old engine's, value for value.
"""
import contextlib

from training import common as C

import numpy as np
import torch

E, CE = C.E, C.CE

GEN1 = {"obs": 13977, "num_card_ids": 185, "cycle_block": 370,
        "max_building_hp": 4008.0, "tower_hp": (4008.0, 2534.0, 2534.0),
        # value of a Crown Tower's cell in the damage-per-tick planes (King, Princess),
        # read off the old engine's fresh board
        "tower_dps_cell": (0.15, 0.1875)}
N_CH = CE.NUM_CHANNELS
SPATIAL = C.SPATIAL_SIZE
CELLS = C.BOARD_H * C.BOARD_W
HAND = C.HAND_SIZE
NUM_EXTRA = CE.NUM_EXTRA_SCALARS
BUILDING_CH = (3, 7)                     # own, enemy
DPS_CH = int(getattr(CE, "CH_DPS", 15))  # own; enemy = +1
IS_GEN2 = hasattr(CE, "LEVEL_START")


def checkpoint_layout(sd):
    """(num_card_ids, has_opp_state, is_v2) read off a state dict."""
    n = int(sd["scalar_mlp.hand_slot.weight"].shape[1])
    return n, any(k.startswith("scalar_mlp.opp_state") for k in sd), \
        any(k.startswith("board.") for k in sd)


def state_dict_of(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return (ck["model"] if isinstance(ck, dict) and "model" in ck else ck), ck


class _Gen1EnvClass:
    """clash_royale_env.ClashRoyaleEnv as python_ai.models.net sees it while an
    old-layout net is constructed: old layout constants, no level / opponent
    state sections; everything else is the live class."""

    NUM_CARD_IDS = GEN1["num_card_ids"]
    CYCLE_BLOCK_SIZE = GEN1["cycle_block"]
    _HIDDEN = ("NUM_LEVEL_SCALARS", "LEVEL_START", "OPP_STATE_SIZE", "OPP_STATE_START",
               "OPP_EVO_OFFSET")

    def __getattr__(self, name):
        if name in self._HIDDEN:
            raise AttributeError(name)
        return getattr(CE, name)

    def __call__(self, *a, **k):
        return CE(*a, **k)


class _Gen1Module:
    ClashRoyaleEnv = _Gen1EnvClass()

    def __getattr__(self, name):
        return getattr(E, name)


@contextlib.contextmanager
def _gen1_layout():
    from python_ai.models import net as netmod
    saved = netmod.clash_royale_env, netmod.NUM_CARD_IDS_LIVE
    netmod.clash_royale_env, netmod.NUM_CARD_IDS_LIVE = _Gen1Module(), GEN1["num_card_ids"]
    try:
        yield netmod
    finally:
        netmod.clash_royale_env, netmod.NUM_CARD_IDS_LIVE = saved


def new_gen1_net(deck=None):
    """A MicroRoyaleNet with the old observation layout, on the running engine."""
    from python_ai.rl.abilities import ability_engine_slots
    with _gen1_layout() as netmod:
        net = netmod.MicroRoyaleNet(num_card_ids=GEN1["num_card_ids"],
                                    num_ability_slots=len(ability_engine_slots(deck or C.deck_ids())))
    assert net.spatial_size + net.scalar_size == GEN1["obs"], (net.spatial_size, net.scalar_size)
    return net


def _fresh_obs():
    g = CE(list(C.deck_ids()), list(C.deck_ids()), 100)
    g.seed(0)
    return g.get_observation_for_team(0)


def _tower_cells():
    """[(side, which, flat cell)] of the six Crown Towers in a team-0 observation,
    side 0 = ours; which 0 King, 1 left, 2 right. Read off a fresh board."""
    obs = np.asarray(_fresh_obs(), np.float32)[:SPATIAL].reshape(N_CH, C.BOARD_H, C.BOARD_W)
    out = []
    for side, ch in enumerate(BUILDING_CH):
        ys, xs = np.nonzero(obs[ch])
        assert len(ys) == 3, f"expected 3 tower cells in channel {ch}, found {len(ys)}"
        cells = sorted(zip(xs.tolist(), ys.tolist()))            # by column: left, King, right
        (xl, yl), (xk, yk), (xr, yr) = cells
        assert xl < xk < xr and yl == yr
        for which, (x, y) in ((0, (xk, yk)), (1, (xl, yl)), (2, (xr, yr))):
            out.append((side, which, y * C.BOARD_W + x))
    return out


from training.obs_v2 import TAIL_SIZE as _TAIL  # noqa: E402  (numpy only)


class Adapter:
    """Current observation(s) -> old layout. Works on a (B, 14459) or (14459,)
    torch tensor or numpy array; returns the same kind."""

    def __init__(self, opp_deck=None, time_ratio=1.0):
        if not IS_GEN2:
            raise RuntimeError("obs_compat.Adapter needs the 14,459-value engine (CR_ENGINE)")
        n2, n1 = CE.NUM_CARD_IDS, GEN1["num_card_ids"]
        self.n_in = int(CE(list(C.deck_ids()), list(C.deck_ids()), 100).observation_size())
        r_build = float(C.MAX_BUILDING_HP) / GEN1["max_building_hp"]
        idx, scale, cap = [], [], []

        def put(src, s=1.0, c=np.inf):
            idx.append(src)
            scale.append(s)
            cap.append(c)

        for i in range(SPATIAL):                                   # (1)
            ch = i // CELLS
            if ch in BUILDING_CH:
                put(i, r_build, 1.0)
            else:
                put(i)
        s2 = SPATIAL
        for i in range(1 + HAND):                                  # (2) elixir, costs
            put(s2 + i)
        oh2 = s2 + 1 + HAND
        for slot in range(HAND):
            for c in range(n1):
                put(oh2 + slot * n2 + c)
        ex2 = oh2 + HAND * n2
        assert ex2 == CE.EXTRA_SCALARS_START
        tower = [h / GEN1["max_building_hp"] for h in GEN1["tower_hp"]]
        for i in range(NUM_EXTRA):                                 # (3)
            if i == 0:
                put(ex2 + i, float(time_ratio))
            elif 3 <= i <= 8:
                put(ex2 + i, tower[(i - 3) % 3])
            else:
                put(ex2 + i)
        cy2 = CE.CYCLE_START
        assert cy2 == ex2 + NUM_EXTRA
        src = list(range(n1))                                      # (4)
        zero = set()
        face = getattr(E, "face_card_id_of", None)
        for d in (opp_deck or ()):
            d = int(d)
            f = int(face(d)) if face is not None else d
            if f != d and d < n1 and f < n1:
                src[d] = f
                zero.add(f)
        for block in range(2):
            for c in range(n1):
                put(cy2 + block * n2 + src[c], 0.0 if c in zero else 1.0)
        assert len(idx) == GEN1["obs"], len(idx)
        self.idx = torch.tensor(idx, dtype=torch.long)
        self.scale = torch.tensor(scale, dtype=torch.float32)
        self.cap = torch.tensor(cap, dtype=torch.float32)
        # Tower cells: fraction * (old max / 4008) while that tower stands.
        self.towers = [(ch * CELLS + cell, ex2 + 3 + 3 * side + which, tower[which])
                       for side, which, cell in _tower_cells()
                       for ch in (BUILDING_CH[side],)]
        # Damage-per-tick planes: a standing tower's own value -> the old value.
        fresh = np.asarray(_fresh_obs(), np.float32)
        self.tower_dps = [((DPS_CH + side) * CELLS + cell,
                           float(fresh[(DPS_CH + side) * CELLS + cell]),
                           GEN1["tower_dps_cell"][min(which, 1)])
                          for side, which, cell in _tower_cells()]

    def __call__(self, obs):
        is_np = isinstance(obs, np.ndarray)
        o = torch.as_tensor(obs, dtype=torch.float32)
        single = o.dim() == 1
        if single:
            o = o.unsqueeze(0)
        if o.shape[1] == self.n_in + _TAIL:
            o = o[:, :self.n_in]            # the obs_v2 tail: an old-layout network never saw it
        if o.shape[1] != self.n_in:
            raise ValueError(f"expected an observation of {self.n_in} values, got {o.shape[1]}")
        out = torch.minimum(o[:, self.idx] * self.scale, self.cap)
        for cell, scalar, k in self.towers:
            alive = o[:, scalar] > 0
            out[:, cell] = torch.where(alive, o[:, cell] * k, out[:, cell])
        for cell, v2, v1 in self.tower_dps:
            mine = (o[:, cell] - v2).abs() < 1e-5
            out[:, cell] = torch.where(mine, torch.full_like(out[:, cell], v1), out[:, cell])
        if single:
            out = out[0]
        return out.numpy() if is_np else out


class Gen1Policy:
    """An old-layout net behind the MicroRoyaleNet inference API, fed current
    observations. Only the methods that read the observation are wrapped."""

    def __init__(self, net, opp_deck=None):
        self.net = net
        self._adapters = {}
        self._last = (None, None)
        self.set_opp_deck(opp_deck)

    def set_opp_deck(self, deck):
        key = tuple(int(c) for c in deck) if deck else ()
        if key not in self._adapters:
            self._adapters[key] = Adapter(key or None)
        self.adapter = self._adapters[key]
        self._last = (None, None)

    def adapt(self, obs):
        if obs is None:
            return None
        if self._last[0] is obs:
            return self._last[1]
        out = self.adapter(obs)
        self._last = (obs, out)
        return out

    def affordability_mask(self, obs):
        return self.net.affordability_mask(self.adapt(obs))

    def extract_features_hires(self, obs):
        return self.net.extract_features_hires(self.adapt(obs))

    def extract_features(self, obs):
        return self.net.extract_features(self.adapt(obs))

    def placement_given_card(self, hx, card_embeds, card_idx, obs=None, spatial_map=None, **kw):
        return self.net.placement_given_card(hx, card_embeds, card_idx, self.adapt(obs), spatial_map, **kw)

    def placement_mask(self, obs, *a, **k):
        return self.net.placement_mask(self.adapt(obs), *a, **k)

    def eval(self):
        self.net.eval()
        return self

    def __getattr__(self, name):
        return getattr(self.net, name)


def load_policy_v3(path, ck=None, when_internal=True):
    """A NetV3 checkpoint (training/net_v3.py) -> (net, info), built from the
    checkpoint's own metadata. Raises on any mismatch with this engine and this
    code: observation length, obs_v2, card ids, the hash of net_v3.py, a missing
    metadata field, a state dict that does not fit.

    info carries what a caller must honour: `decision_ticks` (engine ticks per
    decision the net was trained for), `lead`, `names` (tail names policy of the
    training noise), `obs_v2` = True, the dataset and its fingerprint.

    `when_internal=True` (default): the net draws its WHEN coin itself, so a
    caller that tempers the 5-way card logits only sharpens WHAT / WHERE. A
    caller that uses `net.set_sampling(...)` (eval_ghost) switches to the
    composed, normalised logits instead."""
    from training import net_v3  # noqa: PLC0415
    if ck is None:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    if not IS_GEN2:
        raise ValueError(f"{path}: a v3 checkpoint needs the 14,459-value engine (CR_ENGINE)")
    try:
        net, meta = net_v3.load_v3(ck)
    except (ValueError, RuntimeError, KeyError) as ex:
        raise ValueError(f"{path}: {ex}") from ex
    from python_ai.rl import abilities as A  # noqa: PLC0415
    net.set_ability_slots(A.ability_engine_slots(C.deck_ids()))
    net.set_sampling(when_internal=when_internal)
    info = {"path": path, "arch": "v3", "checkpoint_card_ids": int(meta["num_card_ids"]),
            "engine_card_ids": int(CE.NUM_CARD_IDS), "adapter": False, "obs_v2": True,
            "obs_dim": int(meta["obs_dim"]), "decision_ticks": meta["decision_ticks"],
            "lead": int(meta["lead"]), "names": meta["names"], "dataset": meta["dataset"],
            "dataset_fp": meta["dataset_fp"], "code_hash": meta["code_hash"], "cfg": meta["cfg"],
            "train": meta.get("train")}
    return net, info


def load_policy(path, opp_deck=None):
    """Any checkpoint -> (policy for this engine's observations, info).

    A checkpoint whose layout matches the running engine goes through
    net_v2.load_any. An old-layout MicroRoyaleNet checkpoint is loaded
    strictly into an old-layout net and wrapped in Gen1Policy."""
    sd, ck = state_dict_of(path)
    if isinstance(ck, dict) and ck.get("arch") == "v3":
        return load_policy_v3(path, ck)
    n_ids, has_opp, is_v2 = checkpoint_layout(sd)
    info = {"path": path, "checkpoint_card_ids": n_ids, "engine_card_ids": int(CE.NUM_CARD_IDS),
            "adapter": False}
    if n_ids == int(CE.NUM_CARD_IDS):
        from training.net_v2 import load_any
        return load_any(path), info
    if not (IS_GEN2 and n_ids == GEN1["num_card_ids"] and not has_opp and not is_v2):
        raise ValueError(f"{path}: layout with {n_ids} card ids matches neither the live engine "
                         f"({CE.NUM_CARD_IDS}) nor an old-layout MicroRoyaleNet checkpoint")
    deck = ck.get("deck") if isinstance(ck, dict) else None
    net = new_gen1_net(deck)
    params = {k for k, _ in net.named_parameters()}
    # Buffers describe the engine (which ids are spells), not what was learned:
    # keep the running engine's.
    live = {k: v.clone() for k, v in net.state_dict().items() if k not in params}
    res = net.load_state_dict(sd, strict=False)
    net.load_state_dict(live, strict=False)
    # A missing or unexpected parameter is an error.
    missing = [k for k in res.missing_keys if k in params]
    if missing or res.unexpected_keys:
        raise ValueError(f"{path}: not an old-layout MicroRoyaleNet: missing parameters {missing}, "
                         f"unexpected keys {list(res.unexpected_keys)}")
    info.update(adapter=True, missing_buffers=list(res.missing_keys), tensors=len(sd))
    return Gen1Policy(net.eval(), opp_deck), info
