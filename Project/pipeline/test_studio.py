"""The simulation studio: every model on the page can be watched, with real pictures (needs pygame)."""
import json
import statistics as st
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


@pytest.mark.parametrize("agent", list(REGISTRY["agents"]))
def test_card_shows_the_average_of_all_trainings(agent):
    shown = REGISTRY["agents"][agent]["all_trainings"]
    results = Path(__file__).parents[1] / "MountainCar_Complete_Training_Project_Optimized_v2" / "experiments" / shown["folder"]
    scores = [json.loads(f.read_text())["final_mean_reward"] for f in results.glob("seed_*/final_metrics.json")]
    assert len(scores) == shown["count"] >= 3
    assert shown["mean_reward"] == pytest.approx(st.mean(scores), abs=1e-3) and shown["std_reward"] == pytest.approx(st.stdev(scores), abs=1e-3)
    best = REGISTRY["agents"][agent]["reference_metrics"]["reference_mean_reward"]
    assert min(abs(best - s) for s in scores) < 1e-3, "the model on the page is one of these trainings"
