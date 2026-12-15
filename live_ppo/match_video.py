#!/usr/bin/env python3
"""Side-by-side evidence video of a live run: the real game on the left, the policy's view on
the right.

    .venv/bin/python live_ppo/match_video.py runs/live/<ts>          # -> runs/live/<ts>/match_sbs.mp4

Left:  every recorded frame (raw/), at its recorded time, with the live detector's boxes
       for that exact frame (raw.yolo.jsonl): blue = ours, red = opponent, label + confidence.
Right: the tracked board for the same frame when available, plus the latest policy
       decision. Older recordings show the board at decision time.

Read-only on the run directory; never touches the phone. Battle frames only.
"""
import argparse, bisect, json, sys
from pathlib import Path
import cv2
from match_panels import make_renderer

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--out", type=Path, default=None)
ap.add_argument("--fps", type=float, default=30.0)
ap.add_argument("--max-gap", type=float, default=2.0, help="cap on how long one frame is held")
a = ap.parse_args()
raw = a.run / "raw"

# ---------------------------------------------------------------- inputs
def jl(p):
    """JSON lines; tolerates a last line cut off by an interrupted run"""
    rows = []
    if p.exists():
        for l in p.read_text().splitlines():
            try:
                rows.append(json.loads(l))
            except ValueError:
                pass
    return rows

index = jl(raw / "frames.jsonl")
frames = [r for r in index
          if r.get("in_game") and r.get("file") and (raw / r["file"]).exists()]
if not frames:
    sys.exit(f"no in-game frames in {raw}")
dets = {r["frame"]: r.get("dets", []) for r in jl(a.run / "raw.yolo.jsonl")}
boards = {r["frame"]: r for r in jl(a.run / "tracked_board.jsonl")}
matches = {r["frame"]: boards.get(r["frame"], r)["match"] for r in index if r["in_game"]}
perc = sorted(jl(a.run / "perception.jsonl"), key=lambda r: r["frame"])
perc_frames = [r["frame"] for r in perc]
plays = [r for r in perc if (r.get("decision") or {}).get("card")]
play_frames = [r["frame"] for r in plays]
frame_t = {r["frame"]: r["t_unix"] for r in index}
run_meta = json.loads((a.run / "run.json").read_text()) if (a.run / "run.json").exists() else {}
ckpt = Path((run_meta.get("checkpoint") or {}).get("path", "?")).name

H, W = cv2.imread(str(raw / frames[0]["file"])).shape[:2]
H, W = H - H % 2, W - W % 2

render = make_renderer(W, H, ckpt)

# ---------------------------------------------------------------- write
out = a.out or a.run / "match_sbs.mp4"
vw = None
for cc in ("avc1", "mp4v"):
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*cc), a.fps, (2 * W, H))
    if vw.isOpened():
        break
else:
    sys.exit("could not open a video writer")

written = 0
for i, r in enumerate(frames):
    t_next = frames[i + 1]["t_unix"] if i + 1 < len(frames) else r["t_unix"] + 1 / a.fps
    n = max(1, round(min(t_next - r["t_unix"], a.max_gap) * a.fps))
    j = bisect.bisect_right(perc_frames, r["frame"]) - 1
    p = perc[j] if j >= 0 else None
    match = matches[r["frame"]]
    if p and (p.get("hud") or {}).get("match", matches.get(p["frame"])) != match:
        p = None
    play_index = bisect.bisect_right(play_frames, r["frame"]) - 1
    play = plays[play_index] if play_index >= 0 else None
    if play and ((play.get("hud") or {}).get("match", matches.get(play["frame"])) != match
                 or r["t_unix"] - frame_t.get(play["frame"], 0) >= 1.5):
        play = None
    frame = cv2.imread(str(raw / r["file"]))
    img = render(frame, dets.get(r["frame"], []), p, play, boards.get(r["frame"]))
    for _ in range(n):
        vw.write(img)
    written += n
vw.release()
print(f"{out}: {len(frames)} frames, {len(perc)} decisions, {len(plays)} plays, "
      f"{written / a.fps:.0f} s, codec {cc}")
