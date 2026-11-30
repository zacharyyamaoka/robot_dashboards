"""robot_viewer's copy of robot_models' contracts (channels.CONTRACT_FACTS) never drifts from robot_models itself."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from robot_dashboards.robot_viewer.channels import CONTRACT_FACTS

SRC = Path("/home/bam/robot_models/src")


@pytest.mark.skipif(not (SRC / "robot_models").exists(), reason="robot_models is not on this machine")
def test_the_contract_copy_matches_robot_models():
    sys.path.insert(0, str(SRC))
    try:
        import importlib

        from robot_models.interfaces import CONTRACTS

        utilities = {key: importlib.import_module(f"robot_models.interfaces.{key.split('/')[0]}").UTILITIES
                     for key in CONTRACTS}  # fmt: skip
    finally:
        sys.path.remove(str(SRC))

    def name(t):
        return None if t is None else t.__name__

    live = {key: (name(c.read_type), name(c.command_type), name(c.settings_type), tuple(c.calls),
                  tuple((u.name, u.title, u.side_effect, u.summary) for u in utilities[key]))
            for key, c in CONTRACTS.items()}  # fmt: skip
    assert CONTRACT_FACTS == live
