> **Agents and new readers: start with [AGENTS.md](AGENTS.md)** (current state 2026-12-14, the final checkpoint of the course report, layout, checkpoints, latest reports).

# Clash Royale agent: simulator, training, live play

A Hog 2.6 agent trained in a C++ Clash Royale simulator. It learns first from
recorded human matches (imitation learning), then improves with PPO against a
pool of opponents. The same policy plays the real game on an iPhone through
screen capture and a unit detector. This branch holds the code, simulator and
commands behind the AME 505 final report (December 2026).

![A simulated match in the replay viewer](docs/img/sim_viewer.jpg)
*A simulated match in `engine/web/viewer.html`. Our agent (bottom) plays Hog 2.6. Each tick carries the policy's value estimate and the card it chose.*

```
IL_Replay human matches ──► behaviour cloning ──► PPO vs opponent pool ──► evaluation ──► live play
 (Hugging Face)             training/bc_train     (teacher, BC clone,      against 421      (iPhone mirroring,
                                                   real-player replays,     held-out         YOLO detector,
                                                   own snapshots;           real-player      play_live.py)
                                                   sim-to-real noise)       replays
```

| Piece | Where |
|---|---|
| Simulator (C++, pybind11), scripted teacher, replay viewer | `engine/`, a submodule pointing at our fork [sjdoane/ClashRoyaleAi](https://github.com/sjdoane/ClashRoyaleAi), branch `gen2-patches-0092-0093` (patches 0001-0093, one commit each) |
| Our engine changes (stat audit, timing, body sizes, pathing and more) | `patches/` (already applied on the fork; see `patches/README.md`) |
| The final run's simulator settings (30 mechanics switches, site hooks) | `scripts/sim_env.sh`, `scripts/sim_env.txt`, `training/fix/` |
| Training: data builders, imitation, PPO, opponent pool, rewards, sim-to-real | `training/` |
| The report's evaluation panel (240 fixed simulator games) | `evals/panel/` |
| Simulator demo window | `./sim-demo`, `demo/` |
| Live play: capture, detection, state estimate, taps | `./live`, `play_live.py`, `live_ppo/`, `ios/` |
| Detector training data tools | `video_dataset/` |
| Notes and reports from development | `docs/notes/`, `docs/reports/` |

## Reproduce the report (macOS on Apple Silicon)

You need `git`, [`uv`](https://docs.astral.sh/uv/), `cmake` and `curl` (on macOS: `brew install uv cmake`).

```bash
# 1. Install: Python 3.11 environment and the simulator built from the submodule (patches 0001-0093)
git clone --recurse-submodules https://github.com/sjdoane/clash-royale-project.git
cd clash-royale-project
./setup.sh
scripts/fetch_assets.sh            # the five model files of release v3 (about 115 MB, no sign-in)

# 2. Main result: the fixed panel of 240 simulator games (about 4 minutes on one core)
scripts/sim_env.sh .venv/bin/python -m evals.panel --checkpoint checkpoints/final/ep0686969.pth --out result.json
#    the imitation baseline on the same 240 games
scripts/sim_env.sh .venv/bin/python -m evals.panel --checkpoint checkpoints/il_g3j_L13_ep4.pth --out result_il.json

# 3. Simulator demo (a window; pick a case and press Start)
./sim-demo

# 4. Live demo (iPhone with Clash Royale, mirrored to the Mac: see ios/SETUP.md)
./setup.sh --live
./live
```

`scripts/sim_env.sh` runs a command with the final run's simulator settings: the engine in
`engine/`, its 30 `CR_P0088` mechanics switches and the site hooks in `training/fix` (pocket mask,
projected affordability, imitation label fixes). Every simulator command below runs under it.

**Step 2** prints the score and writes every game (outcome, crowns, tower HP, cards played) to
`result.json`. From a fresh clone the final checkpoint wins **162 of 240** (clone opponent 100 of 120,
scripted teacher 62 of 120) and the imitation policy **66 of 240**. These are the numbers in
the report. The evaluation stored during training gave 160 for the final checkpoint: 231 of its 240 games are identical
to this run, and the 9 that differ (games 12, 24, ..., 108) also differ when the panel is replayed on the training Mac. The panel's 120 seeds
(29240000-29240119) fix the games and the policy's action sampling; each seed is played against the
frozen imitation "clone" and against the scripted teacher, with the 19 decks real opponents used in
our live games (`evals/panel/fixtures.json`, card lists only). `--n 24` runs the first 24 games as a
quick check; `--baseline result_il.json` adds a paired comparison.

**Step 3** opens `demo/viewer.py`. Cases: Hog Rider at the bridge (no tower HP lost), a Goblin Barrel
push replayed from a live match (no HP lost), a swarm at both bridges (about 3,251 HP lost; the IL
variant shows the imitation policy in the same case). Without a display:
`./sim-demo --export --case "Swarm at both bridges"` writes the case as a video to `demo/media/` and
prints the plays and the HP lost. Card pictures are optional (`data/card_art/cards-150/`, not shipped);
without them the units are drawn as labelled circles.

**Step 4** needs an iPhone, a Mac with iPhone Mirroring, a Clash Royale account and Xcode's command
line tools (`swiftc`). `./live` loads `checkpoints/final/ep0686969.pth` (its engine and switches come
from `checkpoints/final/launch.txt`) and the detector `data/det/runs/r6/weights/best.pt`, and saves
each run to `runs/live/<timestamp>/`. `./live --play N` also starts N matches from the menus. Use it
only in Training Camp or a friendly match the other player agreed to, never on ladder.
`docs/notes/LIVE.md` has the options and what went wrong in each session.

## Model files (release v3)

`scripts/fetch_assets.sh` downloads these from the `v3` release of this repository and checks
their SHA-256.

| File | Placed at | What |
|---|---|---|
| `final_ep0686969.pth` | `checkpoints/final/ep0686969.pth` | Final PPO checkpoint (episode 686,969): the panel result and live play |
| `demo_final.pth` | `checkpoints/demo_final.pth` | PPO checkpoint the simulator demo loads (episode 625,873 of the same lineage) |
| `il_g3j_L13_ep4.pth` | `checkpoints/il_g3j_L13_ep4.pth` | Imitation policy: PPO's starting point and the panel baseline |
| `clone_all3j_ep5.pth` | `checkpoints/clone_all3j_ep5.pth` | Imitation of all players' decks: the panel's reactive opponent |
| `detector_r6.pt` | `data/det/runs/r6/weights/best.pt` | YOLOv8 unit detector, round 6 (live play only) |

Checkpoints refuse to load when the network code (`training/net_v3.py`), the observation size or the
engine's card ids do not match, so a successful panel run also checks the build.

## Train

Training cannot be repeated exactly: the final policy comes from several resumed PPO runs whose
settings and data changed along the way, and the 12 simulators run asynchronously. The commands
below are the ones the final runs used. They need data that is not shipped: the IL_Replay datasets
(`scripts/build_data.sh`, see below) and, for the PPO opponent pool, replays and decks from our live
matches (`data/ghost/live3_1128d`, private; set its share to 0 in `--pool-override` to train without).

```bash
scripts/build_data.sh ghosts       # replay opponents and deck pools (IL_Replay download)
scripts/build_data.sh bc           # imitation datasets (hours, about 46 GB)

# Imitation. The shipped il_g3j_L13_ep4 is epoch 4 of this 12-epoch schedule. It was trained on the
# engine at patch 0089 (fork commit 99dd51a) with these 11 switches, on data/bc2/hog_g3j, which was
# rebuilt from hog_g2 with tools that are not in this repository.
CR_ENGINE=$PWD/engine PYTHONPATH=$PWD/training/fix/site PYTHONDONTWRITEBYTECODE=1 \
CR_P0088=tornado,jump,log,turret,king,speed,bankrows,stomp,jumpcol,pocketcells,kingpath \
CR_POCKET_MASK=1 CR_POCKET_REBUILT=1 CR_POCKET_TABLE=verified CR_POCKET_WHERE_AT_LANDING=0 \
CR_IMIT_INFLIGHT=1 CR_IMIT_BADKEEP=1 CR_IMIT_AFFORD=1 CR_IMIT_BADWHAT=1 \
  .venv/bin/python training/fix/imit_launch_bw.py --data data/bc2/hog_g3j --name g3j_L13_Wnone_pk_fxafbw \
  --lead 13 --what-h none --groups 1,2 --epochs 12 --lr 1e-3 --warmup 200 --core-hidden 1024 --core-layers 3 \
  --procs 3 --device mps

# PPO: the final run's arguments (run outcome2hz_1201, which resumed run final24_1129's state at about
# episode 647,000; that run resumed the PPO lineage that started from the imitation policy). Besides
# the IL_Replay data it reads files that are not shipped: --anchor-ckpt, the exploiter checkpoints and
# --bc-noise-root (imitation-data cache), and the live replay store data/ghost/live3_1128d.
scripts/sim_env.sh .venv/bin/python -m training.ppo_pool $(cat training/final_run_args.txt)
```

PPO resumes from `runs/<run>/run/state.pth` when it exists and writes snapshots to
`runs/<run>/run/snapshots/`. `training/README.md`, `training/SIM2REAL_REPORT.md` and
`docs/notes/TRAINING_PLAN.md` cover the design. Tests: `.venv/bin/python -m pytest training/tests -q`
(about ten read `data/ghost/v1`).

To change the simulator, edit `engine/` and rebuild with `./setup.sh`. A gameplay change makes old
win rates incomparable; new behaviour goes behind a default-off `CR_P0088` switch.

## Data and licensing

Training data comes from the IL_Replay dataset on Hugging Face, which has no
licence. It is not in this repository or the assets release.
`scripts/build_data.sh` downloads it and rebuilds everything derived from it
on your machine. Keep it private. Our raw recordings of live matches are not
shipped either, because they contain other players. Videos of the 30 live games in the report, with player names
masked, are in the [`live-games` release](https://github.com/sjdoane/clash-royale-project/releases/tag/live-games). The meta-deck list comes
from the official Clash Royale API.
