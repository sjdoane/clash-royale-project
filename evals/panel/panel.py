"""Fixed, paired full-match evaluation (the report's main simulator result).

240 full simulated matches: fixtures.json holds 120 seeds (29240000-29240119), each played against two
opponents with the same deck: the frozen imitation "clone" (checkpoints/clone_all3j_ep5.pth) and the
scripted teacher (rungs 8-10). The opponent decks are the 19 decks real opponents used in the live
sessions of 2026-11-29 (from the official battle log; only card lists are kept). Sampling as live:
WHAT/WHERE temperature 0.5, forced play at 9.5 elixir.

    scripts/sim_env.sh .venv/bin/python -m evals.panel --checkpoint checkpoints/final/ep0686969.pth --out result.json

Prints and writes the per-match rows and the score (wins of 240). --baseline OTHER.json adds a paired,
deck-clustered comparison. --prepare rebuilt fixtures.json from the live sessions' recordings and
battle log; those are private, so it cannot run from this repository."""
import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import random

import numpy as np
import torch

from training import common as C, ghost, live_battlelog as LB, live_decks_pool, obs_compat
from training.net_v2 import sample_logits
from python_ai.rl import abilities as A


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                       # repository root
CLONE = "checkpoints/clone_all3j_ep5.pth"
# Self-play entry of the opponent pool. Its weight is 0 here, so it is never loaded.
BASE = ROOT / "checkpoints/final/ep0686969.pth"
SPECS = HERE / "fixtures.json"
MATCH_LIMITS = {"125201": 2, "130938": 1, "194951": 7, "201823": 9}
META = HERE / "meta_api_pool_live1128.json"
GHOSTS = [Path("data/ghost/v1"), Path("data/ghost/live3_1128d")]
BUCKETS = ("clone", "teacher")


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metadata(checkpoint):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return {"path": str(checkpoint), "sha256": sha(checkpoint), "ppo": ck.get("ppo")}


def matched_decks():
    log = LB.battles()
    used = set()
    mapped, dropped = [], []
    for suffix, count in MATCH_LIMITS.items():
        path = Path(f"runs/live/20261129-{suffix}/raw/frames.jsonl")
        ends = {}
        with path.open() as stream:
            for line in stream:
                frame = json.loads(line)
                if frame["in_game"] and 1 <= frame["match"] <= count:
                    ends[frame["match"]] = frame["t_unix"]
        for match in range(1, count + 1):
            src = {"session": suffix, "match": match}
            end = ends.get(match)
            battle = LB.match_battle(datetime.fromtimestamp(end), log) if end else None
            if battle is None:
                dropped.append(dict(src, reason="no unique battle log within 20 s"))
                continue
            battle_id = battle["battleTime"]
            if battle_id in used:
                dropped.append(dict(src, reason="duplicate battle log match"))
                continue
            used.add(battle_id)
            cards = LB.side(battle["opponent"][0])["cards"]
            ids, keys = live_decks_pool.to_ids(cards)
            if ids is None:
                dropped.append(dict(src, reason=keys))
                continue
            mapped.append(dict(src, cards=cards, mapped_cards=keys, ids=ids))
    return mapped, dropped


def mark_novel(decks):
    candidates = {tuple(sorted(d["ids"])) for d in decks}
    seen = {tuple(sorted(d["card_ids"])) for d in json.loads(META.read_text())["decks"] if d.get("enabled", True)}
    scanned = {str(META): len(seen)}
    for path in GHOSTS:
        store = ghost.get_store(str(path))
        # Include all stored splits and both unmapped-form fallbacks. The novelty
        # label is conservative relative to the active trainer's train split.
        for mode in (store.ids_exact, store.ids_sub):
            for key in candidates - seen:
                if np.any(np.all(np.sort(mode, axis=-1) == np.asarray(key), axis=-1)):
                    seen.add(key)
        scanned[str(path)] = int(store.n * 2)
    for deck in decks:
        deck["new_exact_deck_in_current_pool_sources"] = tuple(sorted(deck["ids"])) not in seen
    return scanned


def make_fixtures():
    mapped, dropped = matched_decks()
    scanned = mark_novel(mapped)
    unique = list({tuple(sorted(d["ids"])): d for d in mapped}.values())
    novel = [d for d in unique if d["new_exact_deck_in_current_pool_sources"]]
    seen = [d for d in unique if not d["new_exact_deck_in_current_pool_sources"]]
    if not unique:
        raise RuntimeError("No compatible official battle-log decks")
    rng, fixtures = random.Random(4921129), []
    def shuffled(group):
        result = group[:]
        rng.shuffle(result)
        return result
    group = {True: novel, False: seen}
    cycles = {True: shuffled(novel), False: shuffled(seen)}
    for i in range(120):
        requested_novel = i % 2 == 0
        choice = requested_novel if group[requested_novel] else not requested_novel
        if not cycles[choice]:
            cycles[choice] = shuffled(group[choice])
        deck = cycles[choice].pop()
        for kind in BUCKETS:
            spec = {"kind": kind, "name": kind, "deck": deck["ids"], "ghost": None,
                    "level": [11, 11], "start_tick": 0, "build_answer": 1.0}
            if kind == "clone":
                spec.update(ckpt=CLONE, temp=1.0, when_bias=0.2)
            else:
                spec.update(rung=(8, 9, 10, 10)[(i // 2) % 4], build_reserve=True)
            fixtures.append({"id": len(fixtures), "seed": 29240000 + i,
                             "new_exact_deck": deck["new_exact_deck_in_current_pool_sources"],
                             "source": [deck["session"], deck["match"]], "spec": spec})
    atomic_json(SPECS, {"decks": mapped, "unmapped": dropped, "distinct_mapped": len(unique),
                        "distinct_novel": len(novel), "scanned_decks": scanned,
                        "clone_sha256": sha(CLONE), "fixtures": fixtures})
    print(f"Mapped {len(mapped)} official battles to {len(unique)} decks ({len(novel)} novel), "
          f"{len(dropped)} uncovered", flush=True)


def build_env():
    path = HERE / "build_env.py"
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location("panel_build_env", path))
    module.__spec__.loader.exec_module(module)
    # Reuse the run's own environment builder, with the 24h argv exactly.
    arg_file = HERE / "env_argv.txt"
    module.ARGV_FILE = str(arg_file)
    env, _, dt = module.build_env(29240000, {
        "weights": {"ghost": 0, "clone": 0.5, "teacher": 0.5, "self": 0},
        "p_midmatch": 0, "exploiter": {"weight": 0}, "behind": {"share": 0},
        "live": {"share": 0}, "bld": {"share": 0},
        "teacher": {"swarm_bonus": 0, "swarm_save": 0, "lag_share": 0},
    }, str(BASE))
    if dt != 5:
        raise ValueError(f"Expected live decision cadence, got {dt} ticks")
    if env.s2r.cfg.refill:
        raise ValueError("This fixed panel expects sim2real refill lag disabled")
    return env


def abilities(info, slots):
    return A.ready_from_infos({k: np.asarray([v]) for k, v in info.items() if k.startswith("champion")},
                              1, slots)


@torch.inference_mode()
def episode(env, net, fixture, slots):
    seed, spec = fixture["seed"], fixture["spec"]
    torch.manual_seed(seed)
    obs, info = env.reset(seed=seed, options={"spec": spec})
    decisions = 0
    card_calls = {}
    while True:
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32)[None])
        mask = net.affordability_mask(x)
        force = float(x[0, net.spatial_size]) >= 0.94999
        net.set_sampling(what_temp=0.5, where_temp=0.5, when_temp=1.0,
                         when_bias=10000.0 if force else 0.0, when_internal=True)
        f, emb, sp, hi = net.extract_features_hires(x)
        card_logits, a1, a2, _, (hidden, _) = net.step_lstm_and_card(f, None, mask)
        choice = sample_logits(card_logits, 1.0)
        chosen = int(choice.item())
        action = {"card_index": chosen, "target_x": 0., "target_y": 0.}
        if chosen != C.NOOP:
            tile = sample_logits(net.placement_given_card(hidden, emb, choice, x, sp, hires_map=hi), 1.0)
            tx, ty = net.cell_to_xy(tile)
            action.update(target_x=float(tx), target_y=float(ty))
            card = int(env.game.get_hand_for_team(0)[chosen])
            card_calls[card] = card_calls.get(card, 0) + 1
        ab, _, _ = A.sample([v for v in (a1, a2) if v is not None], abilities(info, slots))
        action.update({k: int(v[0]) for k, v in A.action_dict(ab, slots, 1).items()})
        obs, reward, terminal, truncated, info = env.step(action)
        decisions += 1
        if truncated:
            raise RuntimeError(f"Fixture {fixture['id']} unexpectedly truncated")
        if terminal:
            break
    game = env.game
    # The terminal step reward is the engine verdict. Re-scoring from tower
    # HP would call TimeoutRules after regulation and sudden-death finishes.
    if reward not in (-1, 0, 1):
        raise RuntimeError(f"Unexpected engine terminal reward {reward} on fixture {fixture['id']}")
    crowns = [3 if game.get_tower_hp(1-team, 0) <= 0 else
              sum(game.get_tower_hp(1-team, i) <= 0 for i in (1, 2)) for team in (0, 1)]
    return {"id": fixture["id"], "seed": seed, "opp": info["opp_spec"],
            "new_exact_deck": fixture["new_exact_deck"], "bucket": spec["kind"],
            "outcome": int(reward), "crowns": crowns, "decisions": decisions, "cards_called": card_calls,
            "tower_hp": [float(game.get_tower_hp(t, s)) for t in (0, 1) for s in range(3)]}


def compute(checkpoint, fixtures):
    net, _ = obs_compat.load_policy(checkpoint)
    env = build_env()
    slots = A.ability_engine_slots(C.deck_ids())
    rows = []
    for fixture in fixtures:
        rows.append(episode(env, net, fixture, slots))
        if len(rows) % 24 == 0:
            print(f"{Path(checkpoint).name}: {len(rows)}/{len(fixtures)} finished", flush=True)
    return rows


def score(rows):
    y = np.asarray([r["outcome"] for r in rows])
    return {"n": len(y), "wins": int((y == 1).sum()), "draws": int((y == 0).sum()),
            "losses": int((y == -1).sum()), "win_rate": float((y == 1).mean())}


def paired(baseline, candidate):
    for a, b in zip(baseline, candidate, strict=True):
        if any(a[k] != b[k] for k in ("id", "seed", "opp", "bucket", "new_exact_deck")):
            raise ValueError(f"Pair identity mismatch {a['id']}, {b['id']}")
    filters = {"all": lambda r: True, **{k: lambda r, k=k: r["bucket"] == k for k in BUCKETS},
               "new_exact_deck": lambda r: r["new_exact_deck"],
               "seen_exact_deck": lambda r: not r["new_exact_deck"]}
    result = {}
    for name, use in filters.items():
        a, b = [r for r in baseline if use(r)], [r for r in candidate if use(r)]
        if not a:
            continue
        d = np.asarray([int(r["outcome"] == 1) - int(q["outcome"] == 1) for q, r in zip(a, b)])
        # Both fixed opponent variants share the same deck and seed. Cluster the
        # interval by deck so repeated seeds on the same deck stay together.
        keys = [tuple(sorted(json.loads(r["opp"])["deck"])) for r in a]
        residuals = {}
        m = d.mean()
        for key, x in zip(keys, d):
            residuals[key] = residuals.get(key, 0.0) + x - m
        g = len(residuals)
        se = (sum(x*x for x in residuals.values()) * g / (g - 1))**0.5 / len(d) if g > 1 else None
        result[name] = {"baseline": score(a), "candidate": score(b), "delta_win": float(m),
                        "deck_clusters": g, "paired_deck_cluster_se": se, "ci95_normal":
                        [float(m - 1.96 * se), float(m + 1.96 * se)] if se is not None else None}
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, help="Previously computed baseline JSON")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--state-check", type=Path)
    ap.add_argument("--n", type=int, default=240)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.prepare:
        make_fixtures()
        return
    fix = json.loads(SPECS.read_text())
    if args.out is None:
        ap.error("--out is required for match evaluation")
    if not 2 <= args.n <= len(fix["fixtures"]) or args.n % 2:
        ap.error("--n must be even and at most the fixture count")
    if sha(CLONE) != fix["clone_sha256"]:
        raise ValueError("Frozen clone checkpoint hash changed")
    fixtures = fix["fixtures"][:args.n]
    identity = metadata(args.checkpoint)
    if args.state_check:
        state = torch.load(args.state_check, map_location="cpu", weights_only=False)
        if state["episodes"] != identity["ppo"]["episodes"] or state["n_updates"] != identity["ppo"]["updates"]:
            raise ValueError("Final actor and trainer state do not share an episode/update")
        del state
    rows = compute(args.checkpoint, fixtures)
    result = {"checkpoint": identity, "fixture_hash": sha(SPECS), "rows": rows,
              "env_argv_hash": sha(HERE / "env_argv.txt"), "sim2real_refill": False,
              "sampling": {"what_temp": 0.5, "where_temp": 0.5, "when_temp": 1.0, "leak_floor": 9.5},
              "score": {"all": score(rows),
                        **{k: score([r for r in rows if r["bucket"] == k]) for k in BUCKETS}}}
    if args.baseline:
        before = json.loads(args.baseline.read_text())
        for key in ("fixture_hash", "env_argv_hash", "sampling"):
            if before[key] != result[key]:
                raise ValueError(f"Eval protocol differs from baseline in {key}")
        result["baseline_checkpoint"] = before["checkpoint"]
        result["paired"] = paired(before["rows"], rows)
    atomic_json(args.out, result)
    print(args.out, result.get("paired", result["score"]), flush=True)


if __name__ == "__main__":
    main()
