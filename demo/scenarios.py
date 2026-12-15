"""Interactive forks of the deployed actor in the project's game engine.

Cases 0, 2 and 3 inject opposing units on an empty board. Case 1 replays the lead-in of one recorded
Goblin Barrel push (case2_goblin_barrel.json: card plays and board state only) with the simulator
harness in demo/exact, then hands over to the policy. Run under scripts/sim_env.sh (./sim-demo does).
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "exact"))
from evals.panel import panel as P
import simrun as S
import exact as X

CKPT = ROOT / "checkpoints/demo_final.pth"
IL_CKPT = ROOT / "checkpoints/il_g3j_L13_ep4.pth"
CASE2 = Path(__file__).resolve().parent / "case2_goblin_barrel.json"
CASE_NAMES = ("Hog Rider at the bridge", "Goblin Barrel and supporting troops",
              "Swarm at both bridges", "Swarm from the Princess Towers")
OUR = list(X.OUR_DECK)
SEEDS = [50024, 50000, 50000, 50000]
FIXED_POLICY_SEEDS = {0: 50024, 1: 50034}
PRESTART_FRAMES = 15  # 1.5 seconds at the viewer's 10 Hz observation rate
# The opponent spec that env.reset(seed) drew for each case seed in the original demo, pinned here. The
# draw for 50024 picked a recorded deck from the IL_Replay store (not shipped); with the deck given here
# the store is never read and reset() builds the same episode. The demo then replaces the game and the
# opponent (Scripted below), so these only fix the environment's state exactly as it was.
RESET_SPECS = {
    50024: {"build_answer": 1.0, "ckpt": "checkpoints/clone_all3j_ep5.pth", "deck": [132, 187, 133, 61, 28, 75, 20, 33],
            "ghost": None, "kind": "clone", "level": [11, 11], "name": "ep5", "rung": -1, "start_tick": 0,
            "temp": 1.0, "when_bias": 0.2},
    50000: {"build_answer": 1.0, "build_reserve": True, "ckpt": None, "deck": [160, 118, 123, 3, 50, 112, 14, 29],
            "deck_src": "meta", "ghost": None, "kind": "teacher", "level": [11, 11], "name": "meta", "rung": 10,
            "start_tick": 0, "temp": 1.0},
}


def capture(scn, out_dir):
    """Replay a scenario's lead-in in the engine: (game, rows, meta). Our side always gets the real deck
    with its evolution / hero forms. Copy of capture() from the live-exam tools."""
    box = {}
    orig, orig_bd, orig_save, orig_out = S.G.new_game, S.build_deck, X.save_jsonl_gz, X.OUT

    def bd(cids, filler):
        if list(filler) == list(X.OUR_DECK) and set(int(c) for c in cids) <= set(X.OUR_DECK):
            return list(X.OUR_DECK), {168: 1}
        return orig_bd(cids, filler)

    def ng(*a, **k):
        g = orig(*a, **k)
        box["g"] = g
        return g
    S.build_deck, S.G.new_game = bd, ng
    X.save_jsonl_gz = lambda *a, **k: None
    X.OUT = os.path.join(out_dir, "tmp_traces")        # simrun's meta dump lands here
    try:
        rows, meta = S.run(scn, quiet=True)
    finally:
        S.G.new_game, S.build_deck, X.save_jsonl_gz, X.OUT = orig, orig_bd, orig_save, orig_out
    return box["g"], rows, meta


class Scripted:
    """Team 1: the opponent's recorded plays after the cut, cast when due (hand set, elixir 10)."""
    delayable = False

    def __init__(self, plays, deck):
        self.q = sorted(plays, key=lambda p: p["tick"])
        self.deck, self.log = deck, []

    def set_deck(self, d):
        pass

    def set_stage(self, s):
        pass

    def reset(self):
        pass

    def act(self, game, obs1):
        t = int(game.get_current_tick())
        if self.q and self.q[0]["tick"] <= t:
            p = self.q.pop(0)
            cid = int(p["cid"])
            rest = [c for c in self.deck if c != cid][:3]
            ok = game.set_hand_for_team(1, [cid] + rest)
            game.set_elixir_for_team(1, 10.0)
            self.log.append([t, cid, p["tick"], bool(ok)])
            return 0, float(p["x"]), float(S.own_y(1, p["y"]))
        return S.C_NOOP, 0.0, 0.0

    def ability_flags(self, game, obs1):
        return False, False


class TickView:
    """Forward the environment's scheduled actions once and observe each engine tick."""
    def __init__(self, game, on_tick):
        self.game = game
        self.on_tick = on_tick

    def __getattr__(self, name):
        return getattr(self.game, name)

    def step_self_play(self, card, x, y, opponent, ox, oy, ticks, *abilities):
        result = self.game.step_self_play(card, x, y, opponent, ox, oy, 1, *abilities)
        self.on_tick()
        for _ in range(1, ticks):
            if result.done:
                break
            result = self.game.step_self_play(P.C.NOOP, 0., 0., P.C.NOOP, 0., 0., 1,
                                              False, False, False, False)
            self.on_tick()
        return result


class Simulation:
    def __init__(self):
        self.ppo_net, _ = P.obs_compat.load_policy(CKPT)
        self.il_net = None
        self.net = self.ppo_net
        self.env = P.build_env()
        self.slots = P.A.ability_engine_slots(P.C.deck_ids())
        self.tmp = tempfile.TemporaryDirectory()
        self.record = json.loads(CASE2.read_text())
        self.record_hand = (self.record["start_hand"]["elixir"], list(self.record["start_hand"]["hand"]))

    def reset(self, case, seed=None, *, policy_seed=None, imitation=False):
        if imitation and self.il_net is None:
            self.il_net, _ = P.obs_compat.load_policy(IL_CKPT)
        self.net = self.il_net if imitation else self.ppo_net
        seed = SEEDS[case] if seed is None else seed
        env = self.env
        spec = RESET_SPECS.get(seed)
        env.reset(seed=seed, options={"spec": dict(spec)} if spec else None)
        if case == 1:
            s = self.record
            cut = 1478
            # Replay only the recorded lead-in. Retain future cards in deck construction.
            prefix = {**s, "id":"demo_fork", "t1":cut/10,
                      "plays":[dict(p, tick=p["tick"] if p["tick"]<cut else 100000+p["tick"]) for p in s["plays"]]}
            g, _, meta = capture(prefix, self.tmp.name)
            deck = meta["decks"][1]
            queue = [p for p in s["plays"] if p["team"]==1 and p["tick"]>=cut]
            assert not any(p.get("t_tap_end",1e9)<cut/10 and p["tick"]>=cut for p in s["plays"] if p["team"]==0)
            elixir, hand = self.record_hand
            self.limit = 25
        else:
            deck = [15,4,6,11,33,7,8,12]
            g = S.G.new_game(OUR,deck,seed,level0=(11,11),level1=(11,11),max_ticks=3000)
            g.set_current_tick(450)
            hand = [129,125,7,40] if case==0 else [33,7,168,129]
            elixir = 10.0 if case == 2 else 6.0
            group = [(15,3,18)] if case==0 else [(12,3,19),(8,14,19),(6,13,22)]
            if case == 3:
                # Start behind the opposing Princess Towers, keeping the lanes and spacing.
                group = [(card, x, y + 10) for card, x, y in group]
            for cid,x,y in group:
                g.inject(cid,x,y,1,-1.,0)
            # Materialize the injected attackers before capturing the opening board.
            g.step_self_play(P.C.NOOP,0.,0.,P.C.NOOP,0.,0.,1)
            queue = []
            self.limit = {0: 12, 2: 18, 3: 30}[case]
        assert hand and all(c>=0 for c in hand) and g.set_hand_for_team(0,hand)
        g.set_elixir_for_team(0,elixir)
        S.C_NOOP=P.C.NOOP
        env.game = self.g = g
        env.teacher = Scripted(queue,deck)
        env.current_opp_deck = deck
        env._opp_last_tick = None
        self.obs,self.info = env.reobserve(seed)
        if policy_seed is None:
            policy_seed = FIXED_POLICY_SEEDS.get(case, seed)
        torch.manual_seed(policy_seed)
        self.origin=g.get_current_tick()
        self.start_hp=self.hp()
        self.history=[]
        self.actions=[]
        self.last='Ready'
        self.prestart_frames = 0 if imitation else PRESTART_FRAMES
        self.target=None
        self.play_probability = None
        self.card_probabilities = None
        self.decision_hand = None
        self.placement_map = None
        self.done=False

    def hp(self):
        return sum(self.g.get_tower_hp(0,i) for i in range(3))

    @property
    def time(self):
        return (self.g.get_current_tick()-self.origin)/10

    @torch.inference_mode()
    def step(self, on_tick=None):
        if self.done:return
        if self.prestart_frames:
            # Give the simulated unit reader another frame without stepping the
            # engine. Hand, elixir, clock and play history stay at the fork.
            clean = np.asarray(self.g.get_observation_for_team(0), dtype=np.float32)
            reader = self.env._noise
            frame = reader.apply(clean, 1) if reader is not None else clean
            spatial = self.net.spatial_size
            self.obs[:spatial] = frame[:spatial]
            self.last = f'Observing ({self.prestart_frames / 10:.1f} s)'
            self.prestart_frames -= 1
            if on_tick is not None:
                on_tick()
            return
        n=self.net
        x=torch.as_tensor(np.asarray(self.obs,dtype=np.float32)[None])
        n.set_sampling(what_temp=.5,where_temp=.5,when_temp=1.,when_bias=10000. if x[0,n.spatial_size]>=.94999 else 0.,when_internal=True)
        feat,emb,sp,hi=n.extract_features_hires(x)
        mask = n.affordability_mask(x)
        logits,a1,a2,_,(hidden,_)=n.step_lstm_and_card(feat,None,mask)
        # Read the unsampled heads from the same features. The checkpoint sampler's
        # returned logits already condition on its sampled play/wait outcome.
        heads = n.heads(feat, mask)
        self.decision_hand = n.hand_card_ids(x)[0].tolist()
        if heads["has_legal"].item():
            self.play_probability = torch.sigmoid((heads["when"] + n.when_bias) / n.when_temp).item()
            self.card_probabilities = (heads["what"] / n.what_temp).softmax(-1)[0].tolist()
        else:
            self.play_probability = 0.0
            self.card_probabilities = None
        choice=P.sample_logits(logits,1.)
        k=int(choice.item())
        act={"card_index":k,"target_x":0.,"target_y":0.}
        p=float(logits.softmax(-1)[0,k])
        if k!=P.C.NOOP:
            placement = n.placement_given_card(hidden,emb,choice,x,sp,hires_map=hi)
            cell = P.sample_logits(placement, 1.)
            self.placement_map = placement.softmax(-1).reshape(-1, n.board_width).cpu().numpy()
            tx,ty=map(float,n.cell_to_xy(cell))
            act.update(target_x=tx,target_y=ty)
            card=S.info(self.g.get_hand_for_team(0)[k])['name']
            self.history.append((self.time,card,tx,ty))
            self.target=(self.time,tx,ty)
        else:card="Wait"
        self.last=f"{card}   {p:.0%}"
        self.actions.append((self.time,card,round(p,4)))
        ab,_,_=P.A.sample([a for a in (a1,a2) if a is not None],P.abilities(self.info,self.slots))
        act.update({k:int(v[0]) for k,v in P.A.action_dict(ab,self.slots,1).items()})
        if on_tick is not None:
            self.env.game = TickView(self.g, on_tick)
        try:
            self.obs,_,term,trunc,self.info=self.env.step(act)
        finally:
            self.env.game = self.g
        self.done=bool(term or trunc or self.time>=self.limit)
