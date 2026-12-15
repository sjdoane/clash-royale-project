"""Tests for live_ppo/engine_pick.py and the engine-pick block of live_session.sh.

No engine import. The shell test runs only the block cut out of live_session.sh (from its
"# Engine per checkpoint" comment to the next "fi"), never the script itself.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "live_ppo"))
import engine_pick as P  # noqa: E402

BASE = "tornado,jump,log,turret,king,speed,bankrows,stomp,jumpcol,pocketcells,kingpath,jumpedge,walklegs,hogspeed"
CLOAK = BASE + ",cloakboard,bushboard,bushpop,evogb,ghostsplash,ghostcloak"
OLD = (REPO / "build/old/engine").resolve()      # two engine builds; only their paths matter here
NEW = (REPO / "build/new/engine").resolve()


def test_no_launch_txt_no_profile(tmp_path):
    ck = tmp_path / "ep0000100.pth"
    ck.write_bytes(b"x")
    assert P.pick(ck) is None
    with pytest.raises(P.PickError):            # an override only chooses among a run's blocks
        P.pick(ck, "build/new/engine")


def test_final_checkpoint_uses_the_shipped_engine():
    p = P.pick(REPO / "checkpoints/final/ep0686969.pth")
    assert p.engine == (REPO / "engine").resolve() and p.has("cloakboard") and len(p.sw) == 30


def _block(date, engine, sw):
    return (f"date {date}\ninit runs/bc3/x/ep4.pth\nengine {engine}\nsw {sw}\nafford_lead 1\n"
            f"CR_P0088={sw}\nstage C pid 1 {date} flags --kl-end 0.15\n")


def _t(date):
    return time.mktime(time.strptime(date, "%Y-%m-%d %H:%M:%S"))


@pytest.fixture
def fake_run(tmp_path):
    """A fake run: older-build block at d1 (resume 0), newer-build CLOAK block at d2 (resume 1000)."""
    d1, d2 = "2026-11-27 10:00:00", "2026-11-27 20:00:00"
    run = tmp_path / "g2_fake"
    (run / "snapshots").mkdir(parents=True)
    (run / "launch.txt").write_text(
        _block(d1, OLD, BASE)
        + "# a comment; engine_new lines with suffixes are not engine lines\nstart_ref_new x\n"
        + _block(d2, NEW, CLOAK))
    recs = [(_t(d1) + 60, 50, 50), (_t(d1) + 3600, 1000, 50), (_t(d2) + 60, 1050, 50), (_t(d2) + 600, 1500, 50)]
    (run / "progress.jsonl").write_text("".join(json.dumps({"t": t, "episodes": e, "episodes_this_update": n}) + "\n"
                                                for t, e, n in recs))
    (run / "latest.pth").write_bytes(b"x")
    for name, mt in (("ep0000900.pth", _t(d1) + 3000), ("ep0001000.pth", _t(d1) + 3600),
                     ("ep0001100.pth", _t(d2) + 300), ("ep0001200.pth", _t(d1) + 3700)):
        f = run / "snapshots" / name
        f.write_bytes(b"x")
        os.utime(f, (mt, mt))
    return run


def test_fake_run_blocks(fake_run):
    s = fake_run / "snapshots"
    p = P.pick(s / "ep0000900.pth")
    assert p.engine == OLD and P.same_sw(p.sw, BASE)
    p = P.pick(s / "ep0001000.pth")              # the second block resumed from it; the first block wrote it
    assert p.engine == OLD
    p = P.pick(s / "ep0001100.pth")
    assert p.engine == NEW and P.same_sw(p.sw, CLOAK) and p.p0088 == CLOAK
    assert p.has("cloakboard") and p.has("bushboard") and p.has("bushpop")
    with pytest.raises(P.PickError, match="older than that block"):
        P.pick(s / "ep0001200.pth")              # second block by episode, but written before it started
    assert P.pick(s / "ep0001200.pth", "build/new/engine").engine == NEW   # explicit: allowed
    with pytest.raises(P.PickError, match="disagrees"):
        P.pick(s / "ep0000900.pth", "build/new/engine")


def test_fake_run_without_progress(fake_run):
    (fake_run / "progress.jsonl").unlink()
    with pytest.raises(P.PickError, match="cannot tell"):
        P.pick(fake_run / "snapshots" / "ep0001100.pth")
    # an mtime before the second block leaves only the first block as a candidate
    assert P.pick(fake_run / "snapshots" / "ep0000900.pth").engine == OLD


def test_same_profile_blocks_need_no_episode(tmp_path):
    run = tmp_path / "r"
    run.mkdir()
    (run / "launch.txt").write_text(_block("2026-11-27 10:00:00", OLD, BASE)
                                    + _block("2026-11-27 11:00:00", OLD, BASE))
    (run / "latest.pth").write_bytes(b"x")
    p = P.pick(run / "latest.pth")
    assert p.engine == OLD and "same engine" in p.how


def test_inconsistent_block_refused(tmp_path):
    run = tmp_path / "r"
    run.mkdir()
    (run / "launch.txt").write_text(f"date 2026-11-27 10:00:00\nengine {OLD}\nsw {BASE}\n"
                                    f"CR_P0088={CLOAK}\n")
    (run / "latest.pth").write_bytes(b"x")
    with pytest.raises(P.PickError, match="sw"):
        P.pick(run / "latest.pth")


def test_env_check(fake_run):
    p = P.pick(fake_run / "snapshots" / "ep0001100.pth")
    assert P.env_check(None, "build/old/engine", "x") is None        # no profile: never refuses
    assert P.env_check(p, None, None) is None
    assert P.env_check(p, "build/new/engine", ",".join(reversed(CLOAK.split(",")))) is None
    assert "CR_LIVE_ENGINE" in P.env_check(p, "build/old/engine", None)
    assert "CR_P0088" in P.env_check(p, None, BASE)
    assert "CR_P0088" in P.env_check(p, None, "")


def _shell(ckpt, env=None):
    e = {k: v for k, v in os.environ.items() if k not in ("CR_LIVE_ENGINE", "CR_P0088", "CR_LIVE_TRAINED_ON")}
    e.update(env or {})
    return subprocess.run([sys.executable, str(REPO / "live_ppo/engine_pick.py"), "--shell", str(ckpt)],
                          capture_output=True, text=True, env=e)


def test_shell_mode(fake_run, tmp_path):
    plain = tmp_path / "ep0000100.pth"
    plain.write_bytes(b"x")
    r = _shell(plain)
    assert r.returncode == 0 and r.stdout.startswith("PICK_KIND=none\n")
    r = _shell(fake_run / "snapshots" / "ep0001100.pth")
    assert r.returncode == 0
    v = dict(ln.split("=", 1) for ln in r.stdout.splitlines())
    assert v["PICK_KIND"] == "run" and v["PICK_ENGINE"] == str(NEW) and v["PICK_CLOAKED_ALWAYS"] == "1"
    assert v["PICK_P0088"] == CLOAK
    r = _shell(fake_run / "snapshots" / "ep0001100.pth", {"CR_LIVE_ENGINE": "build/old/engine"})
    assert r.returncode == 2 and "CR_LIVE_ENGINE" in r.stderr
    r = _shell(fake_run / "latest.pth")
    assert r.returncode == 2 and "CR_LIVE_TRAINED_ON" in r.stderr
    r = _shell(fake_run / "latest.pth", {"CR_LIVE_TRAINED_ON": "build/old/engine"})
    assert r.returncode == 0 and "PICK_CLOAKED_ALWAYS=0" in r.stdout


def _session_block():
    s = (REPO / "live_ppo/live_session.sh").read_text()
    i = s.index("# Engine per checkpoint")
    j = s.index("\nfi\n", i) + 4
    return s[i:j]


def _run_block(args, env=None):
    e = {k: v for k, v in os.environ.items() if k not in ("CR_LIVE_ENGINE", "CR_P0088", "CR_LIVE_TRAINED_ON")}
    e.update(env or {})
    script = (f'cd {REPO}\nROOT=$PWD\nset -- "$@"\n' + _session_block()
              + '\necho "LIVE_ENGINE=$LIVE_ENGINE"\necho "P88=${CR_P0088-(unset)}"\necho "EFF=$EFF"\n')
    return subprocess.run(["bash", "-c", script, "live_session_block", *args], capture_output=True, text=True, env=e)


def test_live_session_block(fake_run, tmp_path):
    plain = tmp_path / "ep0000100.pth"
    plain.write_bytes(b"x")
    # no --checkpoint: the final checkpoint on the shipped engine
    r = _run_block(["--act"])
    assert r.returncode == 0, r.stderr
    assert f"LIVE_ENGINE={(REPO / 'engine').resolve()}\n" in r.stdout
    # a checkpoint without launch.txt: the default engine, or CR_LIVE_ENGINE, with CR_P0088 untouched
    r = _run_block(["--checkpoint", str(plain)])
    assert f"LIVE_ENGINE={REPO}/engine\n" in r.stdout and "P88=(unset)\n" in r.stdout
    r = _run_block(["--checkpoint", str(plain)], {"CR_LIVE_ENGINE": "build/old/engine", "CR_P0088": BASE})
    assert f"LIVE_ENGINE={REPO}/build/old/engine\n" in r.stdout and f"P88={BASE}\n" in r.stdout
    # a run's checkpoint: its engine and switches; both forms of --checkpoint, the last one wins
    ck = fake_run / "snapshots" / "ep0001100.pth"
    for args in (["--checkpoint", str(ck)], [f"--checkpoint={ck}"],
                 ["--checkpoint", str(plain), "--seconds", "600", "--checkpoint", str(ck)]):
        r = _run_block(args)
        assert r.returncode == 0, r.stderr
        assert f"LIVE_ENGINE={NEW}\n" in r.stdout and f"P88={CLOAK}\n" in r.stdout, (args, r.stdout)
    # a mismatch refuses before anything else runs
    for env in ({"CR_LIVE_ENGINE": "build/old/engine"}, {"CR_P0088": BASE}):
        r = _run_block(["--checkpoint", str(ck)], env)
        assert r.returncode == 1 and "refusing to start" in r.stdout and "LIVE_ENGINE=" not in r.stdout, env
