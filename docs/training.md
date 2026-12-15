# Training

Training has two stages: imitation learning on recorded human matches, then PPO in the
simulator against a pool of opponents. Run every command from the repository root under
`scripts/sim_env.sh` ([simulator.md](simulator.md)).

## Data

```bash
scripts/build_data.sh ghosts   # about 2 GB download, 5 minutes
scripts/build_data.sh bc       # also the imitation datasets: hours, about 46 GB
```

Both steps download the IL_Replay dataset into `data/il_replay/` and skip what already exists.
`ghosts` converts it into the replay-opponent store `data/ghost/v1` and the deck pools in
`data/decks/`. `bc` replays every recorded side through the engine with `training/replay_bc.py`
and writes `data/bc2/hog_g2` (Hog 2.6 sides) and `data/bc2/all_g2` (plus 50,000 sides on other
decks); a finished dataset holds a `READY` file. The released checkpoints were trained on data
built with an older engine, so rebuilt rows differ slightly.

## Imitation learning

`training/bc_train.py` trains the NetV3 network (`training/net_v3.py`) on a `data/bc2` dataset.
Each decision row has targets for when to play, which card, where, and the Hero ability.
`--lead` moves each human play earlier by that many ticks, so the policy anticipates its own
input delay. Checkpoints go to `runs/bc3/<name>/`.

```bash
scripts/sim_env.sh .venv/bin/python training/fix/imit_launch_bw.py \
    --data data/bc2/hog_g2 --name my_clone --epochs 3
```

The launchers in `training/fix/` add label fixes (plays in flight, plays the simulator had to
adjust, elixir projected to the landing), each switched on by an environment variable documented
at the top of the launcher. The PPO start policy (`checkpoints/il_g3j_L13_ep4.pth`) and the
opponent clone (`checkpoints/clone_all3j_ep5.pth`) come from this step.

## PPO

`training/ppo_pool.py` fine-tunes the imitation policy. A KL term to a frozen reference and a
cloning loss on human rows keep it close to human play early in the run; both decay over
training. The arguments of the final run are in `training/final_run_args.txt`:

```bash
scripts/sim_env.sh .venv/bin/python -m training.ppo_pool $(cat training/final_run_args.txt)
```

Running the same command again resumes from `state.pth` in the run folder (`--out`, default
`runs/<run>`), which also holds `progress.jsonl`, `latest.pth` and `snapshots/`; `--fresh`
starts over.

## Opponent pool

Each episode draws one opponent: a recorded human replayed exactly (`ghost`), the frozen
imitation clone (`clone`), the engine's scripted teacher at a drawn strength (`teacher`), or a
snapshot of the policy itself (`self`). Some episodes start mid-match or from a position where
we are behind. Optional sections add a building-heavy teacher (`bld`), exploiter networks
(`training/exploit_train.py`) and replays of our own live matches (`live`).

## Where the settings live

- `training/pool_gen2_default.json`: the default pool, merged with `--pool-override`.
- `training/final_run_args.txt`: trainer arguments, including the pool override.
- `scripts/sim_env.txt`: engine switches and hooks, read by `scripts/sim_env.sh`.
- `training/fix/`: the hooks themselves.

## What cannot be repeated

The final checkpoint comes from several resumed PPO runs, and the 12 simulators run
asynchronously, so a rerun will not match it step for step. `final_run_args.txt` also names
inputs that are not shipped: the exploiter checkpoints, the anchor checkpoint, the noise cache
and the store of our live matches, which show other players and stay private. To run without
them, set `exploiter.weight`, `live.share` and `behind.share` to 0 in `--pool-override` (behind
starts read the live store) and drop `--anchor-ckpt` and `--bc-noise-root`.
