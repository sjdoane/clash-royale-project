# AGENTS.md: start here

This is a guide for agents (and people) picking up this project. State as of **2026-12-14** (final checkpoint of the AME 505 report; the sections below marked 2026-11-27 are history).

## What this is
A bot that plays Clash Royale (the Hog 2.6 deck) against real people on an iPhone.

The pipeline:
1. **Imitation learning (IL):** a policy is trained on top players' replays.
2. **PPO** in a C++ simulator (the `engine/` submodule, our fork of ClashRoyaleAi, with patches up to 0093; the final run's build is called gen2_n).
3. **Live play:** a YOLO detector reads the mirrored iPhone screen, and the policy plays through iPhone Mirroring.

**The target is win rate against real people.** Simulator scores are only a guide: they have overstated live strength before.

## Where things are
| Path | What |
|---|---|
| `engine/` | Simulator submodule: [sjdoane/ClashRoyaleAi](https://github.com/sjdoane/ClashRoyaleAi), branch `gen2-patches-0092-0093`. Mechanics fixes are runtime switches chosen with `CR_P0088=<comma list>`; the final run's 30 are in `scripts/sim_env.txt` (run simulator commands under `scripts/sim_env.sh`). See `patches/README.md` and `patches/pending/`. |
| `training/` | IL (`replay_bc.py`, `net_v3.py`, `obs_v2.py`), PPO (`ppo_pool.py` is the current trainer; opponent pool: replays ("ghosts"), imitation clone, scripted teacher, building-heavy teacher, self-play), reward, observation noise. |
| `evals/` | `evals/panel/`: the report's fixed 240-game panel (`python -m evals.panel`). Evaluation tools: `evals/tools/` (threat rate, opponent scorecard, building-pull probe and more). Earlier probes are in the subfolders. |
| `live_ppo/` | Live driver (`driver.py`), standard session wrapper (`live_session.sh`), engine pick per checkpoint (`engine_pick.py`), HUD and tower readers, offline re-read of recorded matches (`reread.py`), tests in `live_ppo/eval/`. |
| `demo/`, `./sim-demo` | Simulator demo window (`demo/viewer.py`, scenarios in `demo/scenarios.py`). |
| `training/fix/` | Process-wide site hooks of the final run (pocket mask, projected affordability, imitation label fixes), enabled by `scripts/sim_env.sh`. |
| `video_dataset/` | Detector data tools and the live fine-tune tools (`detector/live_ft/`). |
| `card_audit/` | Card stats checked against official data. |
| `docs/` | Official Clash Royale API docs; **`docs/reports/`** holds the most recent findings (read these first, list below). |
| `ios/` | iPhone setup (`ios/SETUP.md`). |

Large files are not in git. The model files of the report are assets of release **v3** of this repository; `scripts/fetch_assets.sh` downloads them (curl, no sign-in). Older checkpoints and the IL dataset were release assets v1/v2 of the private repo `sjdoane/clash-royale-project-assets`.

## Checkpoints (release v3, 2026-12-14)
| Placed at | Role | Panel (240 sim games) |
|---|---|---|
| `checkpoints/final/ep0686969.pth` | Final PPO checkpoint (run outcome2hz_1201), used live | 160 stored / 162 replayed |
| `checkpoints/demo_final.pth` | Checkpoint the simulator demo loads (run final24_1129) | |
| `checkpoints/il_g3j_L13_ep4.pth` | Imitation policy, PPO start, panel baseline | 66 |
| `checkpoints/clone_all3j_ep5.pth` | Imitation "clone" opponent | |
| `data/det/runs/r6/weights/best.pt` | Live detector, round 6 | |

**Live use:** `./live` (after `./setup.sh --live`). The engine and switches for a checkpoint come from the `launch.txt` in its folder (`live_ppo/engine_pick.py`).

## Read these first (`docs/reports/`)
1. `live_20261127pm_audit.md`: latest live session.
   - Big tower damage is **75 % policy choice** (held, misplaced or sent a Hog instead), **23 % elixir** and **3 % perception**.
   - The simulator overstates defence: threat answer rate 0.26 in the sim vs 0.13 live.
2. `live_20261127pm_data_plan.md`: how live sessions become training and eval data (deck pool, ghost store, held-out split).
3. `engine_patch_0091.md` and `engine_patch_0091_switch_plan.md`: latest simulator patch (Royal Ghost and Suspicious Bush on the board, Bush pops, evo Goblin Barrel decoy) and how a mid-run engine switch with revert is done.
4. `imitation_barrel_reader_mismatch.md`: why the IL model ignored Goblin Barrels. Old and new observation readers disagreed; the fix is to give the IL data reader2 from the start.
5. `defence_probe_20261127.md`, `training_side_20261127.md`, `barrel_predictor_verdict.md`, `live_20261127am_decision_audit.md`.
6. `training_plan.md`, `live.md`: older plans and live notes.

## Open work as of 2026-11-27 (history)
- Simulator fidelity for misplaced defence: Electro Giant reflect, Cannon against air, wrong-lane answers (planned patch 0092 / `gen2_m`).
- Live fixes: overtime-clock misread, an elixir read of 0, and a lane-aware option for the leak-floor forced play.
- Fold the 11-27 decks and replays into training at about 250k episodes, keeping the afternoon session held out.

## House rules that matter
- **Judging:** win rate against real people is what counts.
  - Fireball and pocket stats are observe-only.
  - No convoluted rewards and no extra bait weighting.
  - The simulator must not reward plays that fail against people.
- **Training runs:** never run two trainers on the same run folder. Change engine or data mid-run only at a snapshot boundary, with a revert copy, as in the switch plans.
- **Simulator code:** new simulator behaviour goes behind a default-off switch, and with it off the result must be bit-identical.
- **Privacy:** no opponent names or player tags in files; no credentials in the repo.
