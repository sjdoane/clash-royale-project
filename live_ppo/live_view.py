"""Passive macOS companion window for the live recorder."""
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import cv2

from match_panels import make_renderer


class Tail:
    def __init__(self, path, limit):
        self.path = path
        self.offset = 0
        self.rows = deque(maxlen=limit)

    def update(self):
        if not self.path.exists():
            return
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                self.rows.append(json.loads(line))
                self.offset += len(line)


class Feed:
    def __init__(self, run):
        self.raw = run / "raw"
        self.frames = Tail(self.raw / "frames.jsonl", 96)
        self.boxes = Tail(run / "raw.yolo.jsonl", 96)
        self.states = Tail(run / "perception.jsonl", 32)
        self.boards = Tail(run / "tracked_board.jsonl", 96)
        self.label = Path(json.loads((run / "run.json").read_text())["checkpoint"]["path"]).name
        self.render = None
        self.previous = None

    def latest(self):
        for tail in (self.frames, self.boxes, self.boards, self.states):
            tail.update()
        boxes = {r["frame"]: r["dets"] for r in self.boxes.rows}
        boards = {r["frame"]: r for r in self.boards.rows}
        recent = [r for r in self.frames.rows if r.get("file")]
        if not recent:
            return
        row = recent[-1]
        if row["in_game"] and self.boards.path.exists():
            # The JPEG is written before tracking finishes. Show the newest completed
            # frame in this battle and skip older ones if the display falls behind.
            for candidate in reversed(recent):
                if not candidate["in_game"] or candidate["match"] != row["match"]:
                    return
                if candidate["frame"] in boards:
                    row = candidate
                    break
            else:
                return
        elif row["in_game"] and row["frame"] not in boxes and len(recent) > 1:
            prev = recent[-2]
            if prev["match"] == row["match"] and prev["frame"] in boxes:
                row = prev
        idx = row["frame"]
        board = boards.get(idx) if row["in_game"] else None
        match = board["match"] if board else row["match"]
        times = {r["frame"]: r["t_unix"] for r in self.frames.rows
                 if r["in_game"] and r["frame"] <= idx
                 and boards.get(r["frame"], r)["match"] == match}
        states = [p for p in self.states.rows if row["in_game"] and p["frame"] in times
                  and (p.get("hud") or {}).get("match", match) == match]
        decision = states[-1] if states else None
        key = (idx, decision["i"] if decision else None)
        if key == self.previous:
            return
        frame = cv2.imread(str(self.raw / row["file"]))
        if frame is None:
            return
        if self.render is None:
            h, w = frame.shape[:2]
            self.render = make_renderer(w - w % 2, h - h % 2, self.label)
        play = next((p for p in reversed(states) if p["decision"].get("card")
                     and row["t_unix"] - times[p["frame"]] < 1.5), None)
        self.previous = key
        return self.render(frame, boxes.get(idx, []), decision, play, board)


def display(run):
    import AppKit as A
    import objc

    app = A.NSApplication.sharedApplication()
    app.setActivationPolicy_(A.NSApplicationActivationPolicyAccessory)
    app.finishLaunching()
    screen = A.NSScreen.mainScreen().visibleFrame()
    w = min(760, screen.size.width * .48, screen.size.height * .98)
    h = w * 976 / 1098
    x = screen.origin.x + screen.size.width - w - 8
    # Place the panel on the opposite side from the phone window.
    import Quartz as Q
    windows = Q.CGWindowListCopyWindowInfo(Q.kCGWindowListOptionOnScreenOnly, 0) or []
    for info in windows:
        if info.get("kCGWindowOwnerName") == "iPhone Mirroring":
            bounds = info["kCGWindowBounds"]
            if bounds["X"] + bounds["Width"] / 2 > screen.origin.x + screen.size.width / 2:
                x = screen.origin.x + 8
            break
    rect = A.NSMakeRect(x, screen.origin.y + (screen.size.height - h) / 2, w, h)
    style = (A.NSWindowStyleMaskNonactivatingPanel | A.NSWindowStyleMaskTitled |
             A.NSWindowStyleMaskClosable | A.NSWindowStyleMaskResizable)
    panel = A.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(rect, style, A.NSBackingStoreBuffered, False)
    panel.setReleasedWhenClosed_(False)
    panel.setTitle_("Live game and policy view")
    panel.setHidesOnDeactivate_(False)
    view = A.NSImageView.alloc().initWithFrame_(panel.contentView().bounds())
    view.setImageScaling_(A.NSImageScaleProportionallyUpOrDown)
    panel.setContentView_(view)
    panel.orderFrontRegardless()
    feed = Feed(run)
    next_poll = 0.0
    while panel.isVisible() and os.getppid() != 1:
        with objc.autorelease_pool():
            event = app.nextEventMatchingMask_untilDate_inMode_dequeue_(
                A.NSEventMaskAny, A.NSDate.dateWithTimeIntervalSinceNow_(.03), A.NSDefaultRunLoopMode, True)
            if event:
                app.sendEvent_(event)
            now = time.monotonic()
            if now >= next_poll:
                next_poll = now + .025
                img = feed.latest()
                if img is not None:
                    ok, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
                    if ok:
                        data = A.NSData.dataWithBytes_length_(jpeg.tobytes(), jpeg.size)
                        view.setImage_(A.NSImage.alloc().initWithData_(data))
            app.updateWindows()


if __name__ == "__main__":
    os.nice(10)
    cv2.setNumThreads(1)
    display(Path(sys.argv[1]))
