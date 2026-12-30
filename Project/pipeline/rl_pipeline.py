"""Live pipeline of the MountainCar project: the world changes, the monitor sees it, a new model is trained, a check decides, the champion changes.

    python rl_pipeline.py import                     every finished run of the project into MLflow, first champion registered
    python rl_pipeline.py monitor --world varied     40 new episodes with the champion; alarm if it drives too far from the best route
    python rl_pipeline.py retrain --mode stored      candidate = the model trained earlier on varied tracks (2M steps, 45 min on Colab)
    python rl_pipeline.py retrain --mode local --steps 20000     a real, short training on this machine
    python rl_pipeline.py loop --world varied        monitor, then retrain only if the alarm rings
    python rl_pipeline.py reset                      back to the first champion and an empty monitor, to play the demo again
    python rl_pipeline.py serve                      the flows in the Prefect interface, monitor every day (best routes are prepared for 10 checks, later ones take a minute more)

Settings by environment variable: MLFLOW_TRACKING_URI (default: mlflow.db here), PIPELINE_DATA (default: this folder),
ELASTIC_URL (default: none, then nothing is sent to Elasticsearch)."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORLDS, DATA = HERE.parent / "worlds", Path(os.environ.get("PIPELINE_DATA", HERE))
sys.path.insert(0, str(WORLDS))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
import torch  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.artifacts import download_artifacts  # noqa: E402
from mlflow.entities import Metric, Param  # noqa: E402
from prefect import flow, serve, task  # noqa: E402

from eval2d import load  # noqa: E402
from track2d import LEVELS, make_track, plan, rollout  # noqa: E402
from train2d import evaluate_val_tracks  # noqa: E402

torch.set_num_threads(1)                                # small networks: one thread is twice as fast as sixteen
MODEL, FIRST, STORED = "mountaincar-driver", HERE / "models/ppo_v2_s20261301", WORLDS / "results2d_train/ppo_varied_s20261301"
WORLD = {"original": (0,), "varied": (1, 2, 3, 4)}      # the world the champion drives in; levels 5 and 6 stay a final test
ALARM, EPISODES, MONITOR_SEEDS = 1.30, 40, 20_000       # steps / best possible steps, mean of 40 episodes, on tracks nobody trained or chose on; measured in calibrate_alarm.py
VAL_CACHE = HERE / "validation_best_steps.npz"
MARGIN, LEVEL_LOSS = .03, .05                           # a new champion must be better by 0.03 and lose at most 0.05 on any level


def client():
    return MlflowClient(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(DATA / 'mlflow.db').as_posix()}"))


def experiment(c, name):
    e = c.get_experiment_by_name(name)
    if e:
        return e.experiment_id
    local = c.tracking_uri.startswith("sqlite")          # with a server, the server decides where files go
    return c.create_experiment(name, artifact_location=(DATA / "mlartifacts").as_uri() if local else None)


def log_run(c, exp, name, params, metrics, curve=(), folder=None, tags=None):
    run = c.create_run(experiment(c, exp), run_name=name, tags=tags or {}).info.run_id
    now = int(time.time() * 1000)
    points = [Metric(k, float(v), now, 0) for k, v in metrics.items()] + [Metric(k, float(v), now, int(s)) for s, k, v in curve]
    points = [m for m in points if np.isfinite(m.value)]
    for i in range(0, max(len(points), 1), 900):         # MLflow takes at most 1,000 per call
        c.log_batch(run, metrics=points[i:i + 900], params=[Param(k, str(v)[:500]) for k, v in params.items()] if i == 0 else [])
    if folder:
        c.log_artifacts(run, str(folder), "model")
    c.set_terminated(run)
    return run


# ---------- the model ----------
def champion(c):
    v = c.get_model_version_by_alias(MODEL, "champion")
    return v, Path(download_artifacts(run_id=v.run_id, artifact_path="model", tracking_uri=c.tracking_uri))


def register(c, run_id, note):
    if not any(m.name == MODEL for m in c.search_registered_models()):
        c.create_registered_model(MODEL)
    return c.create_model_version(MODEL, source=f"{c.get_run(run_id).info.artifact_uri}/model", run_id=run_id, description=note).version


@torch.no_grad()
def score(folder):
    """The same validation as during training: levels 1 to 4, seeds 500 to 519, every valley. vs_planner: steps / best possible steps, 1 = perfect."""
    r = evaluate_val_tracks(load(Path(folder)), 5, VAL_CACHE)
    return dict(success=r["mean_success"], vs_planner=r["mean_vs_planner"], levels={x["level"]: round(x["vs_planner"], 4) for x in r["per_level"].values()})


BEST = HERE / "best_steps.json"                          # facts about the tracks, not results: kept in git, so the demo does not wait


@lru_cache(maxsize=2)
def _planner(level, seed):
    return plan(make_track(level, seed))


def monitor_episode(seed, world):
    """Track, start and best possible steps of one monitoring episode; the same seed always gives the same episode.
    The best route takes 1 to 3 s to compute the first time."""
    rng = np.random.default_rng(seed)
    t = make_track(int(rng.choice(WORLD[world])), seed)
    x0, key = [rng.uniform(*t.starts[int(rng.integers(len(t.starts)))])], f"{world}-{seed}"
    known = json.loads(BEST.read_text()) if BEST.exists() else {}
    if key not in known:
        steps = int(rollout(t, _planner(t.level, seed if t.level else 0), "raw", x0)["steps"][0])
        known = (json.loads(BEST.read_text()) if BEST.exists() else {}) | {key: steps}
        BEST.write_text(json.dumps(known))
    return t, x0, known[key]


def decide(old, new):
    """The check. Returns the reasons to refuse; empty = accepted."""
    no = []
    if new["success"] < old["success"]:
        no.append(f"finishes less often: {new['success']:.1%} against {old['success']:.1%}")
    if new["vs_planner"] > old["vs_planner"] - MARGIN:
        no.append(f"not better by {MARGIN}: {new['vs_planner']:.3f} against {old['vs_planner']:.3f}")
    no += [f"level {lv} worse by {new['levels'][lv] - v:.3f}" for lv, v in old["levels"].items() if new["levels"][lv] > v + LEVEL_LOSS]
    return no


# ---------- tasks ----------
@task
def import_runs():
    """Finished work of the project, as it is in its files. Safe to repeat: a run already there is skipped."""
    c, done, n = client(), set(), 0
    for e in c.search_experiments():
        done |= {r.data.tags.get("source") for r in c.search_runs([e.experiment_id], max_results=5000)}
    def add(source, *a, **k):
        nonlocal n
        if source not in done:
            log_run(c, *a, **k, tags={"source": source})
            n += 1
    final = HERE.parent / "MountainCar_Complete_Training_Project_Optimized_v2/experiments"
    for f in sorted(final.glob("*/seed_*/final_metrics.json")):
        m = json.loads(f.read_text("utf8"))
        if "grid" in m["algorithm"]:
            continue
        keep = ("final_mean_reward", "final_std_reward", "success_rate", "mean_steps", "best_validation_reward", "training_seconds_this_run", "training_timesteps", "episodes_trained")
        add(f"hill/{f.parent.parent.name}/{f.parent.name}", "1 original hill", f"{m['algorithm']} s{m['train_seed']}",
            dict(algorithm=m["algorithm"], seed=m["train_seed"], **m.get("params", {})), {k: m[k] for k in keep if k in m})
    for d in sorted((WORLDS / "results2d_train").glob("*_s2026*")):
        m, t = json.loads((d / "summary.json").read_text("utf8")), pd.read_csv(d / "eval_trace.csv")
        cols = [x for x in t.columns if x in ("mean_success", "mean_steps", "mean_vs_planner")]
        add(f"tracks/{d.name}", "2 varied tracks", d.name, {k: m[k] for k in ("algorithm", "tracks", "seed", "gamma", "lr", "timesteps") if k in m},
            {f"best_{k}": v for k, v in m["best_val"].items() if isinstance(v, (int, float))}, [(r[t.columns[0]], k, r[k]) for _, r in t.iterrows() for k in cols])
    for d in sorted((WORLDS / "results3d/l4").glob("maps*_s*")):
        m, t = json.loads((d / "summary.json").read_text("utf8")), pd.read_csv(d / "eval_trace.csv")
        add(f"3d/{d.name}", "3 worlds in 3D", d.name, {k: m[k] for k in ("maps", "seed", "decisions", "core3d_hash")},
            {k: m[k] for k in ("final_val_success", "final_val_steps", "best_val_success", "elapsed_seconds")},
            [(r.decisions, k, r[k]) for _, r in t.iterrows() for k in ("mean_success", "mean_steps")])
    if not any(m.name == MODEL for m in c.search_registered_models()):
        s = score(FIRST)
        run = log_run(c, "4 live model", "first champion", dict(origin="PPO of the notebook, original hill"), dict(success=s["success"], vs_planner=s["vs_planner"]), folder=FIRST)
        c.set_registered_model_alias(MODEL, "champion", register(c, run, "PPO trained on the original hill only"))
    print(f"{n} runs imported")
    return n


@task
@torch.no_grad()
def watch(world):
    """40 new episodes: one start each, on tracks never seen before. Written to MLflow and to monitor.csv."""
    c = client()
    v, folder = champion(c)
    log = DATA / "monitor.csv"
    past = len(pd.read_csv(log)) if log.exists() else 0
    policy, rows = load(folder), []
    for i in range(EPISODES):
        t, x0, best = monitor_episode(MONITOR_SEEDS + past + i, world)
        steps = int(rollout(t, policy, "clipped", x0)["steps"][0])
        rows.append(dict(time=pd.Timestamp.now("UTC").isoformat(timespec="seconds"), version=v.version, world=world, level=t.level, track=t.seed, steps=steps, best=best,
                         vs_planner=round(steps / best, 4), finished=steps < t.limit))
    d = pd.DataFrame(rows)
    d.to_csv(log, mode="a", header=not log.exists(), index=False)
    s = dict(vs_planner=float(d.vs_planner.mean()), success=float(d.finished.mean()), steps=float(d.steps.mean()))
    s["alarm"] = s["vs_planner"] > ALARM
    log_run(c, "5 monitoring", f"{world}, champion v{v.version}", dict(world=world, version=v.version), s)
    print(f"champion v{v.version} on the {world} world: {s['vs_planner']:.2f} x the best route, finished {s['success']:.0%}" + ("  -> ALARM" if s["alarm"] else ""))
    return s


@task
def train(mode, steps):
    """The only step that needs a strong machine, so the only one to replace (Colab, A10). Returns the folder of a trained model."""
    if mode == "stored":
        return str(STORED)
    out = Path(tempfile.mkdtemp(prefix="candidate_", dir=DATA))
    _, init = champion(client())
    subprocess.run([sys.executable, str(WORLDS / "train2d.py"), "--algo", "ppo", "--tracks", "varied", "--init-dir", str(init), "--out-dir", str(out), "--overwrite",
                    "--total-steps", str(steps), "--eval-every", str(max(steps // 2, 2048)), "--val-cache", str(VAL_CACHE), "--gamma", "0.9833"], check=True)
    return str(out)


@task
def check_and_switch(folder, mode):
    """Champion against candidate on the validation tracks. The alias moves only if every rule passes."""
    c = client()
    v, old_folder = champion(c)
    old, new = score(old_folder), score(folder)
    no = decide(old, new)
    run = log_run(c, "4 live model", f"candidate ({mode})", dict(mode=mode, against=f"v{v.version}", decision="refused" if no else "accepted", reasons="; ".join(no) or "all rules passed"),
                  dict(success=new["success"], vs_planner=new["vs_planner"], champion_vs_planner=old["vs_planner"], **{f"level_{k}": x for k, x in new["levels"].items()}), folder=folder)
    version = register(c, run, f"candidate, training mode {mode}: " + ("; ".join(no) or "accepted"))
    if not no:
        c.set_registered_model_alias(MODEL, "champion", version)
    print(f"candidate v{version}: {new['vs_planner']:.3f} against {old['vs_planner']:.3f} -> " + ("REFUSED: " + "; ".join(no) if no else "NEW CHAMPION"))
    return dict(accepted=not no, version=version, old=old, new=new, reasons=no)


INDEX = {"settings": {"number_of_shards": 1, "number_of_replicas": 0}, "mappings": {
    "properties": {"@timestamp": {"type": "date"}, "duration_seconds": {"type": "float"}, **{k: {"type": "keyword"} for k in ("run_id", "run_name", "experiment_id", "experiment_name", "status")}},
    "dynamic_templates": [{"metrics": {"match": "metric_*", "mapping": {"type": "float"}}}, {"params": {"match": "param_*", "mapping": {"type": "keyword"}}}]}}


@task(retries=2, retry_delay_seconds=10)
def send_to_elastic():
    """Every MLflow run as one document of the index mlflow-metrics. The run id is the document id, so sending twice changes nothing."""
    url = os.environ.get("ELASTIC_URL")
    if not url:
        return 0
    c, lines = client(), []
    if requests.head(f"{url}/mlflow-metrics", timeout=20).status_code == 404:
        requests.put(f"{url}/mlflow-metrics", json=INDEX, timeout=20).raise_for_status()
    for e in c.search_experiments():
        for r in c.search_runs([e.experiment_id], max_results=5000):
            i = r.info
            lines += [{"index": {"_id": i.run_id}}, {
                "@timestamp": i.start_time, "run_id": i.run_id, "run_name": i.run_name, "experiment_id": e.experiment_id, "experiment_name": e.name, "status": i.status,
                "duration_seconds": ((i.end_time or i.start_time) - i.start_time) / 1000, **{f"metric_{k}": v for k, v in r.data.metrics.items()}, **{f"param_{k}": v for k, v in r.data.params.items()}}]
    if not lines:
        return 0
    a = requests.post(f"{url}/mlflow-metrics/_bulk?refresh=true", data="\n".join(map(json.dumps, lines)) + "\n", headers={"Content-Type": "application/x-ndjson"}, timeout=60)
    a.raise_for_status()
    bad = [x["index"]["error"] for x in a.json()["items"] if "error" in x["index"]]
    if bad:                                              # the bulk call answers 200 even when documents are refused
        raise RuntimeError(f"{len(bad)} documents refused, first: {bad[0]}")
    print(f"{len(lines) // 2} runs in Elasticsearch")
    return len(lines) // 2


def reset():
    """For rehearsals. Nothing is deleted: runs and versions stay in MLflow, the old checks are kept under a dated name."""
    c, log = client(), DATA / "monitor.csv"
    c.set_registered_model_alias(MODEL, "champion", min(int(v.version) for v in c.search_model_versions(f"name='{MODEL}'")))
    if log.exists():
        log.rename(DATA / f"monitor_{pd.Timestamp.now('UTC'):%Y%m%d_%H%M%S}.csv")
    return "champion: version 1, no checks"


# ---------- flows ----------
@flow(name="import")
def import_flow():
    n = import_runs()
    send_to_elastic()
    return n


@flow(name="monitor")
def monitor_flow(world: str = "original"):
    s = watch(world)
    send_to_elastic()
    return s


@flow(name="retrain")
def retrain_flow(mode: str = "stored", steps: int = 20_000):
    r = check_and_switch(train(mode, steps), mode)
    send_to_elastic()
    return r


@flow(name="loop")
def loop_flow(world: str = "varied", mode: str = "stored", steps: int = 20_000):
    if not watch(world)["alarm"]:
        send_to_elastic()
        return "no alarm, nothing to do"
    r = check_and_switch(train(mode, steps), mode)
    if r["accepted"]:
        watch(world)                                     # the proof: the same monitor, new episodes, after the switch
    send_to_elastic()
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["import", "monitor", "retrain", "loop", "reset", "serve"])
    p.add_argument("--world", choices=list(WORLD), default="varied")
    p.add_argument("--mode", choices=["stored", "local"], default="stored")
    p.add_argument("--steps", type=int, default=20_000)
    a = p.parse_args()
    if a.action == "serve":
        serve(monitor_flow.to_deployment("every-day", cron="0 5 * * *", parameters=dict(world=a.world)), retrain_flow.to_deployment("by-hand"), loop_flow.to_deployment("by-hand"), limit=1)
    else:
        print(dict(zip(("import", "reset", "monitor", "retrain", "loop"), (import_flow, reset, lambda: monitor_flow(a.world), lambda: retrain_flow(a.mode, a.steps), lambda: loop_flow(a.world, a.mode, a.steps))))[a.action]())
