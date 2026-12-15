"""Tests that a `three-musketeers` detector class maps to card 80 in the live code.

Both mapping paths must give card 80, and every other class keeps its id.
"""
import ast
import os
import sys
from pathlib import Path

import pytest

REPO = str(Path(__file__).resolve().parents[1])
ENG = os.environ.get("CR_ENGINE") or REPO + "/engine"
sys.path[:0] = [ENG + "/perception", ENG, ENG + "/python_ai", REPO + "/live_ppo"]


@pytest.fixture(scope="module")
def yolo_card_id():
    """driver.yolo_card_id, compiled from driver.py's source, since importing it parses the live command line and starts side processes."""
    from live.unit_to_card import UnitMappingError, _norm, card_id_for  # noqa: PLC0415
    from python_ai.models import perception_encoder as PE  # noqa: PLC0415
    src = open(REPO + "/live_ppo/driver.py").read()
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef) and n.name == "yolo_card_id")
    ns = {"card_id_for": card_id_for, "UnitMappingError": UnitMappingError, "_norm": _norm,
          "E": PE.engine, "_YOLO_ID": {}}
    exec(compile(ast.Module([fn], []), "driver.py:yolo_card_id", "exec"), ns)
    return ns["yolo_card_id"]


def test_new_class_maps_to_card_80(yolo_card_id):
    import opp_plays  # noqa: PLC0415
    assert yolo_card_id("three-musketeers") == 80
    assert opp_plays.card_for_class("three-musketeers") == 80


@pytest.mark.parametrize("cls,cid", [("musketeer", 6), ("musketeer-ev1", 6), ("musketeer-hero", 6),
                                     ("mini-pekka", 5), ("mini-pekka-hero", 5),
                                     ("pekka", 13), ("pekka-ev1", 13),
                                     ("royal-ghost", 47), ("goblin", 4), ("mirror", None)])
def test_other_classes_unchanged(yolo_card_id, cls, cid):
    assert yolo_card_id(cls) == cid


def test_card_80_has_an_observation_row():
    from python_ai.models import perception_encoder as PE  # noqa: PLC0415
    assert 80 in PE.card_table()
