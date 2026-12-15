"""Tests for live_ppo/afford_marker.py: which checkpoints carry the afford_lead marker."""
import json
import sys
from pathlib import Path

import torch

REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, REPO + "/live_ppo")
import afford_marker as AM  # noqa: E402


def blob(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def test_unmarked_checkpoint(tmp_path):
    p = tmp_path / "ep4.pth"
    torch.save({}, p)
    assert AM.check(str(p), blob(p), False) is None
    assert "no afford_lead marker" in AM.check(str(p), blob(p), True)


def test_marked_by_pocket_json(tmp_path):
    p = tmp_path / "ep4.pth"
    torch.save({}, p)
    (tmp_path / "pocket.json").write_text(json.dumps({"afford_lead": 1}))
    assert "pocket.json" in AM.marker(str(p), None)
    assert "Refusing" in AM.check(str(p), None, False)
    assert AM.check(str(p), None, True) is None


def test_copy_marked_by_ppo_init(tmp_path):
    """A PPO snapshot copied out of its run folder is still marked through blob["ppo"]["init"]."""
    init = tmp_path / "bc" / "ep4.pth"
    init.parent.mkdir()
    (init.parent / "pocket.json").write_text(json.dumps({"afford_lead": 1}))
    p = tmp_path / "copy.pth"
    torch.save({"ppo": {"init": str(init)}}, p)
    assert "PPO init" in AM.marker(str(p), blob(p))
    assert "Refusing" in AM.check(str(p), blob(p), False)


def test_copy_of_unmarked_stays_unmarked(tmp_path):
    p = tmp_path / "plain.pth"
    torch.save({"ppo": {"init": "runs/bc/plain/ep4.pth"}}, p)
    assert AM.marker(str(p), blob(str(p))) is None


def test_sidecar(tmp_path):
    p = tmp_path / "x.pth"
    torch.save({}, p)
    assert AM.marker(str(p), {}) is None
    (tmp_path / "x.pth.afford_lead.json").write_text(json.dumps({"afford_lead": 1}))
    assert "sidecar" in AM.marker(str(p), {})


def test_launch_txt_last_line_wins(tmp_path):
    (tmp_path / "snapshots").mkdir()
    p = tmp_path / "snapshots" / "ep1.pth"
    torch.save({}, p)
    (tmp_path / "launch.txt").write_text("afford_lead 1\nafford_lead 0\n")
    assert AM.marker(str(p), {}) is None
    (tmp_path / "launch.txt").write_text("afford_lead 0\nafford_lead 1\n")
    assert "launch.txt" in AM.marker(str(p), {})
