"""Navigate the live mirror between matches, using visible button labels."""
import json
import os
import signal
import subprocess
import time

import cv2


class BatchPlay:
    def __init__(self, repo):
        self.lock = repo / 'runs/live/.live_session.lock'
        self.helper = repo / 'build/live_tools/menu_text'
        self.count = int(os.getenv('CR_LIVE_BATCH_COUNT') or 0)
        if self.count:
            (self.lock / 'batch-count').write_text(str(self.count))
        (self.lock / 'batch-ready').touch()
        self.done = 0
        self.last_scan = self.last_tap = self.entered = self.result_since = 0
        self.active = self.finished = self.between_matches = False

    def update(self, in_game, actuator):
        if self.finished or actuator is None:
            return
        now = time.monotonic()
        if not self.count:
            if now - self.last_scan < 1:
                return
            self.last_scan = now
            request = self.lock / 'batch-count'
            if request.exists():
                self.count = int(request.read_text())
            else:
                return
        if in_game:
            self.entered = self.entered or now
            if not self.between_matches and now - self.entered >= 2:
                self.active = True
            return
        self.entered = 0
        if now - self.last_scan < 1 or now - self.last_tap < 3:
            return
        self.last_scan = now
        window = actuator.client.window
        _, _, width, height = window.refresh()
        image = window.capture()
        ok, encoded = cv2.imencode('.jpg', image)
        if not ok:
            return
        run = subprocess.run([self.helper], input=encoded.tobytes(), capture_output=True, timeout=5)
        if run.returncode:
            return
        labels = [(r['text'].strip().lower(), r['x'], r['y']) for r in json.loads(run.stdout)]
        target = self.choose(labels, now)
        if target:
            x, y = target
            actuator.flush()
            actuator.client.tap_sequence([(x * width, y * height)])
            self.last_tap = now

    def choose(self, labels, now):
        battle = next(((x,y) for t,x,y in labels if t == 'battle' and .14<x<.86 and .59<y<.88), None)
        vs = any(t == 'vs' and .4<x<.6 and .45<y<.62 for t,x,y in labels)
        ok = next(((x,y) for t,x,y in labels if t in ('ok','okay','continue','next') and .15<x<.85 and .62<y<.98), None)
        if vs:
            self.result_since = self.result_since or now
        result = vs or (ok and (self.active or self.result_since))
        if self.active and (result or battle):
            self.active = False
            self.between_matches = True
            self.done += 1
            print(f'[batch] Finished {self.done}/{self.count}', flush=True)
            if self.done == self.count:
                self.finished = True
                os.kill(os.getpid(), signal.SIGINT)
                return None
        if battle:
            self.between_matches = False
            self.result_since = 0
            return battle
        if ok and (result or self.between_matches):
            return ok
        if vs and now - self.result_since >= 5:
            return (.5, .88)
        return None
