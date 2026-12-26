"""The simulation studio: every model on the page can be watched, with real pictures (needs pygame)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent / "studio"))
from core.engine import load_registry, watch_agent_episode  # noqa: E402

REGISTRY = load_registry()


@pytest.mark.parametrize("agent", list(REGISTRY["agents"]))
def test_watch_an_episode(agent):
    frames = []
    result = watch_agent_episode(agent, 2_100_000, frames.append, REGISTRY)
    assert result["success"] and result["steps"] == len(frames) - 1 == -result["total_reward"]
    assert frames[0]["frame"].shape == (400, 600, 3) and (frames[0]["frame"] != frames[-1]["frame"]).any(), "the car moves"
