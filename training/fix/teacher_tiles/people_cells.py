"""People's pocket cells by card kind for the teacher's pocket switch (ruling 3b-8). Copy of
runs/review_1126/people_pocket_tiles.py (same store, sample, definitions, frame: mirrored column 0 edge .. 8 king-side centre,
own-frame row 16-22), split by kind: "wincon" = the reviewer's bridge-crossing win-condition list, "troop" = every other troop.
Writes people_cells.json {kind: [[dx, row, prob], ...]} for site/sitecustomize.py."""

import os, sys, numpy as np, collections, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from training import ghost as G
st = G.get_store()
codes = st.eligible("train", "any")
rng = np.random.default_rng(0); codes = rng.choice(np.asarray(codes), size=min(80000, len(codes)), replace=False)
info = {}
for k in range(len(st.keys)):
    try:
        cid = G.engine_id(st.keys[k]); ci = G.card_info(cid) if cid is not None else None
    except Exception: ci = None
    info[k] = ci
def nm(k):
    try: return G.card_name(G.engine_id(st.keys[k]))
    except Exception: return st.keys[k]
rowmap = np.array([G.tile_row_to_engine(r) for r in range(32)])
card = collections.defaultdict(lambda: [0, 0]); cells = collections.Counter(); rows = collections.Counter(); cols = collections.Counter()
wc_cells = collections.Counter()
kind_cells = {"wincon": collections.Counter(), "troop": collections.Counter()}
for code in codes:
    m, side = int(code)//2, int(code)%2
    a, b = int(st.play_off[m]), int(st.play_off[m+1])
    sel = np.flatnonzero(np.asarray(st.play_side[a:b]) == side) + a
    if not len(sel): continue
    keys = np.asarray(st.play_key[sel]); x = np.asarray(st.play_x[sel])/1000.0; y = np.asarray(st.play_y[sel])/1000.0
    tk = np.asarray(st.play_tick20[sel])
    if 1 - side == 1: x, y = 18.0 - x, 32.0 - y
    col = np.clip(np.floor(x), 0, 17).astype(int); row = rowmap[np.clip(np.floor(y).astype(int), 0, 31)]
    opened = set()
    for i in np.argsort(tk, kind="stable"):
        k = int(keys[i]); ci = info[k]
        if not ci or ci.get("is_spell") or ci.get("deploy_anywhere") or ci.get("is_building"): continue
        lane = int(col[i] >= 9); inp = row[i] <= 17
        if inp and lane not in opened: opened.add(lane); continue      # the opening play itself is not counted (as in store_counts)
        if lane not in opened: continue
        n = nm(k); card[n][1] += 1
        if inp:
            card[n][0] += 1
            dx = int(col[i]) if col[i] <= 8 else 17 - int(col[i]); r = 33 - int(row[i])
            cells[(dx, r)] += 1; rows[r] += 1; cols[dx] += 1
            if n in ("Hog Rider", "Royal Hogs", "Battle Ram", "Ram Rider", "Giant", "Hero Giant", "Royal Giant", "Goblin Giant", "Golem", "Wall Breakers"):
                wc_cells[(n, dx, r)] += 1
                kind_cells["wincon"][(dx, r)] += 1
            else:
                kind_cells["troop"][(dx, r)] += 1
tot = {k: sum(c.values()) for k, c in kind_cells.items()}
out = {k: [[int(dx), int(r), n / tot[k]] for (dx, r), n in sorted(c.items(), key=lambda kv: -kv[1])] for k, c in kind_cells.items()}
out["_n"] = tot
out["_source"] = "ghost store train/any, 80k sampled sides (seed 0), troops after the lane's first pocket play"
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "people_cells.json"), "w"), indent=0)
for k in ("wincon", "troop"):
    print(k, tot[k], [(dx, r, round(100 * p, 1)) for dx, r, p in out[k][:10]])
