"""The official battle log of the recorded live matches: the opponent's true deck, crowns and final towers.

    CR_PLAYER_TAG=... .venv/bin/python -I training/live_battlelog.py --pull   # token: ~/.config/cr_api/token

The API returns only the last 30 or so battles, so every pull is kept as
data/live_battlelog/battlelog_<UTC>.json and battles() merges them by battle time. The files hold other
players' names and tags: they stay local and are read as data only.

A recording is matched by time: `battleTime` is the end of the battle and lies close to the recording's last
in-game frame (raw/frames.jsonl `t_unix`). Cards: `evolutionLevel` 1 = Evolution, 2 = Hero, given only for a
card in a slot where the form is active.
"""
import datetime
import glob
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(REPO, "data", "live_battlelog")
END_LAG_S = (-20.0, 20.0)      # battleTime minus the recording's last in-game frame
FORMS = {1: "ev1", 2: "hero"}


def when(b):
    """Local wall-clock time of a battle (naive datetime)."""
    t = datetime.datetime.strptime(b["battleTime"], "%Y%m%dT%H%M%S.%fZ")
    return t.replace(tzinfo=datetime.timezone.utc).astimezone().replace(tzinfo=None)


def battles(d=DIR):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "battlelog_*.json"))):
        for b in json.load(open(f)):
            out[b["battleTime"]] = b
    return [out[k] for k in sorted(out)]


def match_battle(end, log):
    """The battle that ended with the recording whose last in-game frame was at `end` (local naive
    datetime, e.g. datetime.fromtimestamp(t_unix)), or None."""
    hit = [b for b in log if END_LAG_S[0] <= (when(b) - end).total_seconds() <= END_LAG_S[1]]
    return hit[0] if len(hit) == 1 else None


def side(p):
    """One player's entry -> dict(cards [(name, form)], crowns, king hp, princess hp list, leaked)."""
    return {"cards": [(c["name"], FORMS.get(c.get("evolutionLevel"), "")) for c in p["cards"]],
            "crowns": int(p.get("crowns") or 0), "king": p.get("kingTowerHitPoints"),
            "princess": list(p.get("princessTowersHitPoints") or []),
            "leaked": float(p.get("elixirLeaked") or 0.0)}


def pull():
    import subprocess  # noqa: PLC0415
    tag = os.environ["CR_PLAYER_TAG"].lstrip("#")
    tok = (os.environ.get("CR_API_TOKEN") or open(os.path.expanduser("~/.config/cr_api/token")).read()).strip()
    os.makedirs(DIR, exist_ok=True)
    out = os.path.join(DIR, "battlelog_" + datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ") + ".json")
    r = subprocess.run(["curl", "-s", "--max-time", "30", "-o", out, "-w", "%{http_code}", "-H",
                        "Authorization: Bearer " + tok,
                        "https://api.clashroyale.com/v1/players/%23" + tag + "/battlelog"],
                       capture_output=True, text=True)
    print("HTTP", r.stdout, "->", out)
    if r.stdout.strip() != "200":
        raise SystemExit(open(out).read()[:300])
    print(len(json.load(open(out))), "battles;", len(battles()), "kept in all pulls")


if __name__ == "__main__":
    import sys
    if "--pull" in sys.argv:
        pull()
    else:
        for b in battles():
            o = side(b["opponent"][0])
            print(f"{when(b):%m-%d %H:%M:%S} {b['team'][0]['crowns']}-{o['crowns']} "
                  + ", ".join(n + ("*" + f if f else "") for n, f in o["cards"]))
