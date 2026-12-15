# Simulator

`engine/` is a submodule pointing at [sjdoane/ClashRoyaleAi](https://github.com/sjdoane/ClashRoyaleAi),
our fork of [itzik123/ClashRoyaleAi](https://github.com/itzik123/ClashRoyaleAi), branch
`gen2-patches-0092-0093`. Each of our engine changes is one commit on that branch: card statistics
checked against the wiki (`card_audit/`), match timing, unit body sizes, pathing and river
crossing, thrown-spell flight, missing cards and forms. `./setup.sh` builds the Python module
`clash_royale_env` into `engine/python_ai/`.

## Settings of the final run

Gameplay changes made late in the project are runtime switches, off by default, so that results
with all switches off stay identical to the older engine. A process selects them with
`CR_P0088=<comma list>`. The final run used 30 of them; `scripts/sim_env.sh` sets them from
`scripts/sim_env.txt` together with:

- `CR_ENGINE`: the engine root (default `engine/`); `training/common.py` and the live driver read it.
- `PYTHONPATH=training/fix/site`: a `sitecustomize.py` that loads the hooks in `training/fix/`
  (pocket mask, projected affordability, imitation label fixes, the people-like tiles of the
  scripted teacher) in every process, including the trainer's worker processes.
- `BLD_TABLE`: the building-pull table of this engine build (`training/bld_pull_gen2n.json`,
  made by `evals/tools/bld_pull_probe.py`).

Run every simulator command under it:

```bash
scripts/sim_env.sh .venv/bin/python -m evals.panel --checkpoint checkpoints/final/ep0686969.pth --out result.json
```

A PPO run folder keeps a `launch.txt` with the engine and switches of every (re)launch
(`checkpoints/final/launch.txt` for the final checkpoint). `live_ppo/engine_pick.py` reads it so
that live play uses the engine the checkpoint was trained on.

## Changing the simulator

Edit `engine/` and rebuild with `./setup.sh`. A gameplay change makes earlier win rates
incomparable, so put new behaviour behind a default-off switch and check that results with it
off are unchanged. Checkpoints store the engine's observation size and card ids and refuse to
load on a mismatch.

## Viewer

`engine/web/viewer.html` replays a recorded simulated match ([example](img/sim_viewer.jpg)).
`./sim-demo` (`demo/viewer.py`) plays prepared cases with the final policy; `demo/scenarios.py`
defines them, and `demo/exact/` replays the lead-in of a recorded live push in the simulator.
