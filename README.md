# Clash Royale agent: simulator, training, live play

An agent that plays Clash Royale with the Hog 2.6 deck. It learns from recorded human matches
(imitation learning), then improves with PPO in a C++ simulator against a pool of opponents. The
same policy plays the real game on an iPhone, reading the screen with a YOLOv8 unit detector and
tapping through macOS iPhone Mirroring. This is the code behind our AME 505 final report.

![A simulated match in the replay viewer](docs/img/sim_viewer.jpg)

## Results

| Evaluation | PPO policy | Imitation baseline |
|---|---|---|
| Simulator panel, 240 fixed games | 162 wins (67.5%) | 66 wins (27.5%) |
| Live iPhone games, 30 selected matches | 8 wins (26.7%), several checkpoints | – |

The panel is 120 seeds, each played against a frozen imitation opponent and against the
engine's scripted teacher, with the 19 decks our live opponents used (`evals/panel/`). The seed
also fixes the policy's sampling. The evaluation during training scored the final checkpoint at
160; replaying the panel from a fresh clone gives 162, the number in the report.

The 30 live games were chosen partly by outcome; they are not consecutive and were played by
several checkpoints of the same run. Of the 30 most recent live games at the time, 4 were wins.
Videos of the 30 games, with player names masked, are in the
[`live-games` release](https://github.com/sjdoane/clash-royale-project/releases/tag/live-games).

## Install

macOS on Apple Silicon, with `git`, [`uv`](https://docs.astral.sh/uv/), `cmake` and `curl`
(`brew install uv cmake`).

```bash
git clone --recurse-submodules https://github.com/sjdoane/clash-royale-project.git
cd clash-royale-project
./setup.sh                 # Python 3.11 venv and the simulator built from engine/
scripts/fetch_assets.sh    # model files from release v3 (about 115 MB, checked by SHA-256)
```

## Reproduce the panel result

```bash
scripts/sim_env.sh .venv/bin/python -m evals.panel --checkpoint checkpoints/final/ep0686969.pth --out result.json
scripts/sim_env.sh .venv/bin/python -m evals.panel --checkpoint checkpoints/il_g3j_L13_ep4.pth --out result_il.json
```

Each run takes about 4 minutes on one core and writes every game to the output file. `--n 24`
plays the first 24 games as a quick check; `--baseline result_il.json` adds a paired comparison.
`scripts/sim_env.sh` sets the final run's simulator settings
([docs/simulator.md](docs/simulator.md)); run every simulator command under it. Checkpoints
refuse to load when the network code, observation size or card ids do not match.

## Demo

`./sim-demo` plays prepared cases in the simulator and shows, at each decision, the
probability of playing, of each card, and where the card would go.
`./sim-demo --export --case "Swarm at both bridges"` writes a video to `demo/media/` instead.

## Live play

```bash
./setup.sh --live          # also the detector environment (.venv-det)
./live                     # one session that places cards; output in runs/live/<timestamp>/
```

This needs an iPhone with Clash Royale, a Mac with iPhone Mirroring, and Xcode's command line
tools. Use it only in Training Camp or in a friendly battle the other player agreed to. Setup,
dry runs and options are in [docs/live.md](docs/live.md) and [ios/SETUP.md](ios/SETUP.md).

## Training

[docs/training.md](docs/training.md) covers the data, imitation learning and PPO. Training
cannot be repeated exactly: the final policy comes from several resumed PPO runs, the 12
simulators run asynchronously, and part of the opponent pool came from our own live matches,
which are not shipped.

## Repository layout

| Path | Contents |
|---|---|
| `engine/` | Simulator submodule: our fork of ClashRoyaleAi |
| `training/` | Networks, imitation learning, PPO, opponent pool, reward; `fix/` holds the run's hooks |
| `evals/` | The panel and evaluation tools |
| `demo/`, `sim-demo` | Simulator demo |
| `play_live.py`, `live`, `live_ppo/`, `ios/` | Live play |
| `video_dataset/` | IL_Replay conversion; detector runtime |
| `card_audit/` | Engine card statistics checked against the wiki |
| `scripts/` | Simulator settings, asset download, data builds |

Tests: `.venv/bin/python -m pytest training/tests live_ppo -q`. Tests that need data which is not
shipped are skipped with the reason.

## Data and licences

Training data comes from the [IL_Replay](https://huggingface.co/datasets/VanguardX101/IL_Replay)
dataset on Hugging Face, which has no licence. It is not in this repository or its releases;
`scripts/build_data.sh` downloads it and rebuilds everything derived from it on your machine.
Keep it private. Our recordings of live matches are not shipped either, apart from the masked
clips in the `live-games` release, because they show other players. Live results were scored with the official Clash Royale API. Clash Royale is a
trademark of Supercell; this project is not affiliated with or endorsed by Supercell.

## Acknowledgements

- [ClashRoyaleAi](https://github.com/itzik123/ClashRoyaleAi) by itzik123: the simulator engine,
  the base PPO trainer and the live loop we build on (licence in `engine/LICENSE`). Our changes
  are commits on the fork [sjdoane/ClashRoyaleAi](https://github.com/sjdoane/ClashRoyaleAi).
- [IL_Replay](https://huggingface.co/datasets/VanguardX101/IL_Replay) by VanguardX101: the human
  replays used for imitation learning and as replay opponents.
- [KataCR](https://github.com/wty-yy/KataCR) by wty-yy: detector baseline, arena crop and part
  of the detector's training frames.
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics): the unit detector.
