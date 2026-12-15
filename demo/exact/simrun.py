"""Replay one exact scenario in the simulator (build/gen2_m, the trainer's 24 CR_P0088 switches; source env.sh).

usage: scripts/sim_env.sh .venv/bin/python demo/exact/simrun.py scenarios/<id>.json [--quiet]
writes traces/<id>.sim.jsonl.gz (one row per tick) and traces/<id>.sim_meta.json

Scenario JSON (see SCENARIO_SCHEMA.md):
  t0, t1            match seconds of the window (engine tick = round(10 * t))
  plays             [{team, cid, x, y (BOARD frame, team 0 at the bottom), tick, ...}]
                    cid = the engine id of the form actually seen: an evolved cast uses the evolution id,
                    a plain cast of an evolution card uses the base id (face_card_id_of).
  abilities         [{team, cid (hero/champion card id), tick}]
  start             {towers: [6 hp] (own king, own L, own R, opp king, opp L, opp R; 0 = destroyed) or "real",
                     king_awake: [bool team0, bool team1],
                     units: [{team, cid, x, y, hp, deploy_ticks}]  (injected at t0, board frame)}
  filler            {"0": [ids], "1": [ids]}  the real decks (padding for the scenario deck)
Setup before t0 (engine tick 0..~120, then set_current_tick(t0)): evolution counters pre-cycled so every
evolved cast in the window is evolved (casts on a far corner, then cleared with injected enemy Rockets),
destroyed Princesses destroyed, awake Kings woken (hp < max, 4 s), then towers set to their real health.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact as X  # noqa: E402
sys.path.insert(0, X.REPO)
from training import ghost as G  # noqa: E402
import clash_royale_env as E  # noqa: E402

H = 34
ROCKET = 30
CORNER = {0: (1.0, 1.0), 1: (1.0, 32.0)}         # board frame, legal for 2x2 buildings, far from towers


def info(cid):
    return E.get_card_info(int(cid))


def special_kind(cid):
    ci = info(cid)
    if ci.get("is_evolution"):
        return "evo"
    if ci.get("is_hero") or ci.get("is_champion"):
        return "hero"
    return None


def build_deck(cids, filler):
    """Legal 8-card deck holding every card id in cids. Evolutions in slots 0 / 2, heroes and champions in
    slots 1 / 2 (CardRegistry::validateDeckSlots), plain cards anywhere. -> (deck, {hero cid: slot})."""
    need = list(dict.fromkeys(int(c) for c in cids))
    evos = [c for c in need if special_kind(c) == "evo"]
    heroes = [c for c in need if special_kind(c) == "hero"]
    plain = [c for c in need if special_kind(c) is None]
    deck = [None] * 8
    if len(evos) > 2 or len(heroes) > 2 or len(evos) + len(heroes) > 3:
        raise ValueError(f"too many special cards {evos} {heroes}")
    for c in evos:
        deck[0 if deck[0] is None else 2] = c
    for c in heroes:
        if deck[1] is None:
            deck[1] = c
        elif deck[2] is None:
            deck[2] = c
        else:
            raise ValueError("no hero slot")
    pad = [int(c) for c in filler if special_kind(c) is None and int(c) not in need]
    pad += [E.face_card_id_of(int(c)) for c in filler if special_kind(c) is not None]
    pad += [0, 1, 2, 3, 4, 6, 8, 9, 10, 11]
    order = [3, 4, 5, 6, 7, 0, 1, 2]
    for c in plain:
        i = next(i for i in order if deck[i] is None)
        deck[i] = c
    for i in order:
        if deck[i] is None:
            c = next(c for c in pad if c not in deck)
            deck[i] = c
    if len(need) > 8:
        raise ValueError("more than 8 distinct cards")
    return deck, {c: deck.index(c) for c in heroes}


def own_y(team, y):
    return y if team == 0 else (H - 1) - y


def noop(g, n=1):
    for _ in range(n):
        g.step_self_play_fast(G.NOOP, 0, 0, G.NOOP, 0, 0, 1, False, False, False, False)


def cast(g, team, cid, x, y, deck):
    """Cast cid for team at board (x, y) now. -> True if the engine accepted it."""
    rest = [c for c in deck if c != cid][:3]
    if not g.set_hand_for_team(team, [cid] + rest):
        return False
    g.set_elixir_for_team(team, 10.0)
    before = g.get_elixir_spent(team)
    a = [G.NOOP, 0, 0, G.NOOP, 0, 0]
    a[3 * team:3 * team + 3] = [0, float(x), float(own_y(team, y))]
    g.step_self_play_fast(a[0], a[1], a[2], a[3], a[4], a[5], 1, False, False, False, False)
    return g.get_elixir_spent(team) > before


def clear_board(g):
    """Inject enemy Rockets on every non-tower unit until the board is empty (setup only)."""
    for _ in range(12):
        us = [u for u in g.get_units() if not u["tower"]]
        if not us:
            return True
        for u in us:
            g.inject(ROCKET, float(u["x"]), float(u["y"]), 1 - int(u["team"]))
        noop(g, 25)
    return not [u for u in g.get_units() if not u["tower"]]


def set_towers(g, want):
    for team in (0, 1):
        for sl in range(3):
            j = 3 * team + sl
            hp = float(g.get_tower_hp(team, sl))
            w = float(want[j])
            if hp <= 0:
                continue
            if w <= 0:
                if sl > 0:
                    g.destroy_tower(team, sl)
                continue
            w = min(float(g.get_tower_max_hp(team, sl)), max(1.0, round(w)))
            if abs(w - hp) > 0.5:
                g.set_tower_hp(team, sl, w)


def unit_row(u):
    return {"id": u["id"], "c": u["card_id"], "n": u["name"], "tm": u["team"], "x": round(u["x"], 3),
            "y": round(u["y"], 3), "hp": round(u["hp"], 1), "sh": round(u["shield_hp"], 1), "tg": u["target_id"],
            "dp": u["deploy_ticks"], "fz": u["freeze_ticks"], "fly": bool(u["flying"]), "b": bool(u["building"])}


def run(scn, quiet=False):
    T0 = int(round(scn["t0"] * 10))
    T1 = int(round(scn["t1"] * 10))
    plays = sorted(scn.get("plays", []), key=lambda p: p["tick"])
    abil = sorted(scn.get("abilities", []), key=lambda a: a["tick"])
    start = scn.get("start", {})
    decks, hero_slot = {}, {}
    for team in (0, 1):
        cids = [p["cid"] for p in plays if p["team"] == team] + [a["cid"] for a in abil if a["team"] == team]
        filler = scn.get("filler", {}).get(str(team)) or (X.OUR_DECK if team == 0 else [])
        decks[team], hero_slot[team] = build_deck(cids, filler)
    for team in (0, 1):
        for a in abil:
            if a["team"] == team and hero_slot[team].get(int(a["cid"])) not in (1, 2):
                raise ValueError(f"ability card {a['cid']} not in slot 1/2")
    lvl = scn.get("level", 11)
    lv = scn.get("levels") or [[lvl, lvl], [lvl, lvl]]     # per team [card level, tower level]
    g = G.new_game(decks[0], decks[1], int(scn.get("seed", 1)), level0=tuple(lv[0]), level1=tuple(lv[1]),
                   max_ticks=int(scn.get("max_ticks", 3000)))
    g.set_tower_hit_log(True)
    meta = {"id": scn["id"], "decks": decks, "hero_slot": {str(k): v for k, v in hero_slot.items()},
            "T0": T0, "T1": T1, "setup": [], "plays": [], "abilities": []}
    # --- setup: evolution counters ----------------------------------------------------------------------------
    evo_needed = {}
    for p in plays:
        if special_kind(p["cid"]) == "evo":
            evo_needed.setdefault((p["team"], int(p["cid"])), 0)
            evo_needed[(p["team"], int(p["cid"]))] += 1
    for (team, cid), n in evo_needed.items():
        if n > 1:
            meta["setup"].append(f"WARN team {team} card {cid}: {n} evolved casts in the window, only the first is evolved")
        st = g.get_evolution_state(team).get(cid)
        k = int(st[0]) if st else 0
        for _ in range(k):
            ok = cast(g, team, cid, *CORNER[team], decks[team])
            noop(g, 12)
            clear_board(g)
            meta["setup"].append(f"precycle team {team} card {cid} ok={ok}")
        meta["setup"].append(f"evo state team {team} card {cid} -> {g.get_evolution_state(team).get(cid)}")
    if evo_needed:
        noop(g, 12)
        meta["setup"].append(f"board cleared {clear_board(g)}")
    # --- setup: towers, King wake ---------------------------------------------------------------------------
    want = start.get("towers")
    if want is None or want == "real":
        want = list(X.Match(scn["sess"], scn["m"]).tower_hp(scn["t0"]))
    awake = start.get("king_awake", [False, False])
    full = [float(g.get_tower_max_hp(t, s)) for t in (0, 1) for s in range(3)]
    for team in (0, 1):
        for sl in (1, 2):
            if want[3 * team + sl] <= 0:
                g.destroy_tower(team, sl)
        if awake[team] and want[3 * team + 1] > 0 and want[3 * team + 2] > 0:
            g.set_tower_hp(team, 0, full[3 * team] - 1)
    noop(g, 45)
    clear_board(g)
    meta["king_awake_sim"] = [bool(u["awake"]) for t in (0, 1) for u in g.get_units()
                              if u["tower"] and u["team"] == t and abs(u["x"] - 8.5) < 0.6 and u["y"] in (2.5, 30.5)]
    g.set_current_tick(T0)
    set_towers(g, want)
    meta["towers_t0"] = [float(g.get_tower_hp(t, s)) for t in (0, 1) for s in range(3)]
    meta["towers_want"] = [float(w) for w in want]
    hits0 = len(g.get_tower_hits())
    # --- units already on the board ---------------------------------------------------------------------------
    meta["start_units"] = []
    for u in start.get("units", []):
        before = {v["id"] for v in g.get_units()}
        g.inject(int(u["cid"]), float(u["x"]), float(u["y"]), int(u["team"]), float(u.get("hp", -1)),
                 int(u.get("deploy_ticks", 0)))
        new_ids = [v["id"] for v in g.get_units() if v["id"] not in before]
        meta["start_units"].append({"team": int(u["team"]), "cid": int(u["cid"]), "x": float(u["x"]),
                                    "y": float(u["y"]), "ids": new_ids})
        meta["setup"].append(f"inject {u} -> ids {new_ids}")
    # --- the window ---------------------------------------------------------------------------------------------
    rows = []
    pi, ai = 0, 0
    t = g.get_current_tick()
    while t < T1:
        due = {0: [], 1: []}
        while pi < len(plays) and plays[pi]["tick"] <= t:
            due[plays[pi]["team"]].append(plays[pi])
            pi += 1
        ab = [False, False, False, False]
        while ai < len(abil) and abil[ai]["tick"] <= t:
            a = abil[ai]
            sl = hero_slot[a["team"]][int(a["cid"])]
            ready = bool(g.is_champion_ability_ready(a["team"], sl))
            g.set_elixir_for_team(a["team"], 10.0)
            ab[2 * a["team"] + sl - 1] = True
            meta["abilities"].append({"team": a["team"], "cid": a["cid"], "tick": t, "slot": sl, "ready": ready})
            ai += 1
        act = [G.NOOP, 0.0, 0.0, G.NOOP, 0.0, 0.0]
        placed = []
        for team in (0, 1):
            if len(due[team]) > 1:   # the engine takes one card per team per tick: later ones go next tick
                for p in due[team][1:]:
                    p["tick"] = t + 1
                plays[pi:pi] = due[team][1:]
                plays.sort(key=lambda p: p["tick"])
                due[team] = due[team][:1]
            if due[team]:
                p = due[team][0]
                cid = int(p["cid"])
                rest = [c for c in decks[team] if c != cid][:3]
                ok = g.set_hand_for_team(team, [cid] + rest)
                g.set_elixir_for_team(team, 10.0)
                act[3 * team:3 * team + 3] = [0, float(p["x"]), float(own_y(team, p["y"]))]
                placed.append((team, p, ok, g.get_elixir_spent(team)))
        if placed or any(ab):
            g.step_self_play_fast(act[0], act[1], act[2], act[3], act[4], act[5], 1, ab[0], ab[1], ab[2], ab[3])
        else:
            noop(g)
        for team, p, ok, spent0 in placed:
            acc = ok and g.get_elixir_spent(team) > spent0
            meta["plays"].append({"team": team, "cid": int(p["cid"]), "name": info(p["cid"])["name"], "tick": t,
                                  "want_tick": p.get("tick"), "x": p["x"], "y": p["y"], "accepted": bool(acc),
                                  "label": p.get("label", "")})
        t = g.get_current_tick()
        hits = g.get_tower_hits()
        new = hits[hits0:]
        hits0 = len(hits)
        rows.append({"t": t, "u": [unit_row(u) for u in g.get_units() if not u["tower"]],
                     "tw": [float(g.get_tower_hp(tt, s)) for tt in (0, 1) for s in range(3)],
                     "sp": [{"tm": s["team"], "c": s["card_id"], "x": round(s["x"], 2), "y": round(s["y"], 2),
                             "i": s["ticks_to_impact"]} for s in g.get_pending_spells()],
                     "h": [list(h) for h in new],
                     "kw": [bool(u["awake"]) for u in g.get_units() if u["tower"] and abs(u["x"] - 8.5) < 0.6
                            and u["y"] in (2.5, 30.5)]})
    os.makedirs(os.path.join(X.OUT, "traces"), exist_ok=True)
    X.save_jsonl_gz(os.path.join(X.OUT, "traces", f"{scn['id']}.sim.jsonl.gz"), rows)
    json.dump(meta, open(os.path.join(X.OUT, "traces", f"{scn['id']}.sim_meta.json"), "w"), indent=1)
    if not quiet:
        print(json.dumps({k: meta[k] for k in ("decks", "setup", "king_awake_sim", "towers_t0")}, indent=None))
        for p in meta["plays"]:
            print("play", p)
        for a in meta["abilities"]:
            print("ability", a)
    return rows, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    path = a.scenario if os.path.isabs(a.scenario) else os.path.join(X.OUT, a.scenario) \
        if not os.path.exists(a.scenario) else a.scenario
    run(json.load(open(path)), a.quiet)


if __name__ == "__main__":
    main()
