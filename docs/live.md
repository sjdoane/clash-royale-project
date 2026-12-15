# Live play

The policy plays the real game on an iPhone. The Mac captures the iPhone Mirroring window,
reads the board from each frame and clicks inside the window, which Mirroring turns into
touches. Use it only in Training Camp or in a friendly battle the other player agreed to.

Setup: `./setup.sh --live`, `scripts/fetch_assets.sh` (includes the detector), then
[ios/SETUP.md](../ios/SETUP.md) for Mirroring permissions and `ios/geometry.json`.

## What a session does

`./live` runs `live_ppo/live_session.sh --act` with the final checkpoint and the standard driver
flags. The session script reads the engine and `CR_P0088` switches the checkpoint was trained
with from `checkpoints/final/launch.txt` and refuses to start on a mismatch, pauses a running
`training.ppo_pool` trainer until it exits, and starts `play_live.py`. That checks the
checkpoint, detector weights and window geometry, then runs `live_ppo/driver.py`: the YOLOv8
detector in a side-car process, a unit tracker, HUD readers for clock, tower health, hand and
elixir, the policy, and drag-to-play taps. A session lasts `--seconds` (3600 by default);
Ctrl-C ends it cleanly.

## Dry run

`./live` always places cards. To watch the policy decide without touching the game, run the
session script without `--act`, with the driver flags `./live` uses:

```bash
live_ppo/live_session.sh --checkpoint checkpoints/final/ep0686969.pth \
    --driver-flags="--loop-timestamps --ability tap --dump-obs --leak-floor 9.5 --elixir-est digit --tap-mode drag --pocket-mask --afford-project --forced-lane --pending-spend"
```

## Main options

- `./live --play N` plays N matches in a row, pressing Battle and OK between them by reading
  button labels. Battle on the main screen starts a ladder match, so use this only where the
  next battle is one the rule above allows.
- Arguments after the session script's own go to `play_live.py`: `--seconds`, `--live-view`
  (game and policy board side by side), `--no-record`, `--no-video`, `--temp`, and
  `--device iphone` for WebDriverAgent over USB.
- `.venv/bin/python live_ppo/driver.py --help` lists the driver flags.

## Replaying a recording

```bash
live_ppo/live_session.sh --checkpoint checkpoints/final/ep0686969.pth \
    --replay runs/live/<timestamp>/raw --seconds 60
```

A replay never taps and refuses `--act`; it still needs `ios/geometry.json`.

## Output

Each run writes `runs/live/<YYYYMMDD-HHMMSS>/`:

- `run.json` and `session.json`: checkpoint, hash, engine, switches, command, exit code
- `live.log`: the console output
- `placements.jsonl`, `perception.jsonl` (what the policy was fed at each decision) and `overlay/`
- `latency.jsonl`, `board_age.csv`: timing, read by `live_ppo/latency_report.py`
- `raw/`, `raw.yolo.jsonl`: every frame with its timestamp and detector boxes
  ([live_ppo/RECORDING.md](../live_ppo/RECORDING.md))
- `obs.f32` with `--dump-obs`, `tracked_board.jsonl` with `--live-view`, and `match_sbs.mp4`,
  rendered after the run
