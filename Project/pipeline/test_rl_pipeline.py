"""python -m pytest -q   (the first run computes the best routes of the 80 validation tracks: 2 to 3 min, then a few seconds)"""
import copy

import pytest

import rl_pipeline as p

OLD = dict(success=1., vs_planner=1.47, levels={1: 1.57, 2: 1.31, 3: 1.53, 4: 1.48})


def better(by, **levels):
    new = copy.deepcopy(OLD)
    new["vs_planner"] -= by
    new["levels"].update({int(k[1:]): v for k, v in levels.items()})
    return new


def test_check_refuses_and_accepts():
    assert p.decide(OLD, better(.04)) == []
    assert p.decide(OLD, copy.deepcopy(OLD)), "the same model again is no progress"
    assert p.decide(OLD, better(.02)), "too small a gain"
    assert p.decide(OLD, better(.2, l2=1.40)), "one level became worse"
    assert p.decide(OLD, better(.2) | dict(success=.99)), "finishes less often"


def test_scores_are_those_of_the_training_logs():
    first, stored = p.score(p.FIRST), p.score(p.STORED)
    assert first["vs_planner"] == pytest.approx(1.474322, abs=1e-4)
    assert stored["vs_planner"] == pytest.approx(1.146173, abs=1e-4)
    assert first["success"] == stored["success"] == 1


def test_whole_loop(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "DATA", tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    n = p.import_runs.fn()
    assert n == 38 + 12 + 6 and p.import_runs.fn() == 0, "all runs, and nothing twice"
    assert p.watch.fn("original")["alarm"] is False
    assert p.watch.fn("varied")["alarm"] is True
    same = p.check_and_switch.fn(str(p.FIRST), "test")
    assert not same["accepted"] and int(p.champion(p.client())[0].version) == 1
    new = p.check_and_switch.fn(str(p.STORED), "test")
    assert new["accepted"] and int(p.champion(p.client())[0].version) == int(new["version"])
    assert p.import_runs.fn() == 0 and int(p.champion(p.client())[0].version) == int(new["version"]), "a restart or an update keeps the champion"
    assert p.watch.fn("varied")["alarm"] is False
    p.reset()
    assert int(p.champion(p.client())[0].version) == 1 and not (tmp_path / "monitor.csv").exists() and list(tmp_path.glob("monitor_*.csv"))


def test_elastic_documents(tmp_path, monkeypatch):
    """No server needed: catches what would be sent."""
    import json
    sent = []

    class Answer:
        status_code = 404
        raise_for_status = staticmethod(lambda: None)
        json = staticmethod(lambda: {"items": []})
    monkeypatch.setattr(p, "DATA", tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("ELASTIC_URL", raising=False)
    assert p.send_to_elastic.fn() == 0, "no address, nothing sent"
    monkeypatch.setenv("ELASTIC_URL", "http://nowhere")
    monkeypatch.setattr(p.requests, "head", lambda *a, **k: Answer)
    monkeypatch.setattr(p.requests, "put", lambda *a, **k: sent.append(k["json"]) or Answer)
    monkeypatch.setattr(p.requests, "post", lambda *a, **k: sent.append(k["data"]) or Answer)
    p.log_run(p.client(), "5 monitoring", "one check", dict(world="varied"), dict(vs_planner=1.2))
    assert p.send_to_elastic.fn() == 1
    doc = json.loads(sent[1].splitlines()[1])
    assert doc["metric_vs_planner"] == 1.2 and doc["param_world"] == "varied" and doc["experiment_name"] == "5 monitoring"
