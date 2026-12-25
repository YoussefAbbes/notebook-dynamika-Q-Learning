"""The 2D test: every trained MountainCar-v0 model on the seven tracks, no training. python eval2d.py  (python eval2d.py gate: step 1 only)

1. Gate: each model must first repeat the score its notebook reported on the 1,000 v0 test starts.
2. 20 tracks per level, every valley, from rest. Main score: position clipped at -1.2 ("clipped"), because v0 has a wall there and
   the Q-tables clip by themselves; the unclipped view ("valley") is reported next to it. Blind rule for comparison.
Results: results2d/runs.csv (one row per model, view, track and valley), results2d/summary.csv (per algorithm and level).

python eval2d.py trained: the models trained further by train2d.py (results2d_train), best and last checkpoint, clipped view only.
Results: results2d/trained_v0.csv (original hill, 1,000 starts, 200 steps), trained_runs.csv, trained_summary.csv."""
import os
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
import pickle
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from track2d import LEVELS, blind_rule, drive, make_track, rollout, start_points

HERE = Path(__file__).parent
MODELS, OUT = HERE.parent / "MountainCar_Complete_Training_Project_Optimized_v2", HERE / "results2d"
TRAINED = HERE / "results2d_train"
LOW, HIGH = np.array([-1.2, -.07], np.float32).astype(float), np.array([.6, .07], np.float32).astype(float)      # v0's box
TRACKS, CHUNK, EPISODES, VIEWS = 20, 5, 10, ("clipped", "valley")


class Dueling(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature = nn.Sequential(nn.Linear(2, 256), nn.ReLU())
        self.value_stream = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
        self.adv_stream = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 3))

    def forward(self, x):
        h = self.feature(x)
        a = self.adv_stream(h)
        return self.value_stream(h) + a - a.mean(1, keepdim=True)


class Standard(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 3))

    def forward(self, x):
        return self.net(x)


def load(folder, which="best"):
    """A trained model as a function: observations [B, 2] -> actions [B], exactly as its notebook played it."""
    if (folder / "best_q_table.npz").exists():
        z, rng = np.load(folder / "best_q_table.npz"), np.random.default_rng(0)
        q, n = z["q_table"], int(z["n_bins"])
        best = np.isclose(q, q.max(2, keepdims=True))

        def table(o):
            i, j = np.clip(np.floor((o - LOW) / (HIGH - LOW) * n).astype(int), 0, n - 1).T
            return (best[i, j] * rng.uniform(.1, 1, (len(o), 3))).argmax(1)         # ties: at random, as in training
        return table
    if (folder / f"{which}_model.pt").exists():
        c = torch.load(folder / f"{which}_model.pt", map_location="cpu", weights_only=True)
        net = {"standard": Standard, "dueling": Dueling}[c["architecture"]]()
        net.load_state_dict(c["model_state_dict"])
        return lambda o: net(torch.from_numpy(o)).argmax(1).numpy()
    from stable_baselines3 import PPO
    # the saved learning-rate schedule is code compiled by Colab's Python: running it on another version crashes. Training only, so replaced.
    ppo = PPO.load(folder / f"{which}_model.zip", device="cpu", custom_objects=dict(learning_rate=0., lr_schedule=lambda _: 0., clip_range=lambda _: .2))
    norm = pickle.loads((folder / f"{which}_vecnormalize.pkl").read_bytes())     # our own file
    mean, std, c = norm.obs_rms.mean, np.sqrt(norm.obs_rms.var + norm.epsilon), norm.clip_obs
    return lambda o: ppo.predict(np.clip((o - mean) / std, -c, c).astype(np.float32), deterministic=True)[0]


def catalogue():
    t = pd.read_csv(MODELS / "tables/all_runs_individual_metrics.csv")
    t = t[t.apply(lambda r: folder_of(r).exists(), axis=1)]
    return t[~t.algorithm.str.contains("grid", case=False)].reset_index(drop=True)


def folder_of(r):
    return MODELS / "models" / re.sub(r"[^a-z0-9\-]+", "_", r.algorithm.lower()) / f"seed_{int(r.train_seed)}"


def trained():
    """(name, seed, folder, checkpoint) of the 12 further trained models, both checkpoints."""
    found = [(f"{algo} {arm}, {which}", 20261300 + k, TRAINED / f"{algo.lower()}_{arm}_s{20261300 + k}", which)
             for algo in ("PPO", "DQN") for arm in ("varied", "original") for which in ("best", "last") for k in (1, 2, 3)]
    assert all(f[2].is_dir() for f in found)
    return found


@torch.no_grad()
def v0_score(i):
    """Did it forget the original hill?"""
    name, seed, folder, which = trained()[i]
    t = make_track(0)
    run = rollout(t, load(folder, which), "raw", start_points(t, 0, 1000).astype(np.float32).astype(float))
    return dict(algorithm=name, seed=seed, steps=np.minimum(run["steps"], 200).mean(), success=(run["steps"] <= 200).mean())


@torch.no_grad()
def gate(i):
    """Same 1,000 starts and 200-step limit as the notebook's final test."""
    r, t = catalogue().iloc[i], make_track(0)
    x0 = start_points(t, 0, 1000).astype(np.float32).astype(float)
    steps = np.minimum(rollout(t, load(folder_of(r)), "raw", x0)["steps"], 200)
    return dict(algorithm=r.algorithm, seed=int(r.train_seed), notebook=-r.final_mean_reward, here=steps.mean(), notebook_success=r.success_rate)


@torch.no_grad()
def test(job):
    torch.set_num_threads(1)
    level, seeds, mode = job
    if mode == "trained":
        players, views = [(name, seed, load(folder, which)) for name, seed, folder, which in trained()], ("clipped",)
    else:
        players, views = [(r.algorithm, int(r.train_seed), load(folder_of(r))) for r in catalogue().itertuples()] + [("Blind rule", 0, blind_rule)], VIEWS
    rows = []
    for s in seeds:
        track = make_track(level, s)
        for name, seed, policy in players:
            for view in views:
                reached, nxt, steps, ratio, valley = drive(policy, track, view, EPISODES)
                for v in range(valley.max() + 1):
                    m = valley == v
                    rows.append((name, seed, view, level, s, v, reached[m].mean(), nxt[m].mean(), steps[m].mean(), ratio[m].mean()))
    return rows


if __name__ == "__main__":
    t0 = time.time()
    mode = "trained" if sys.argv[1:] == ["trained"] else "v2"
    prefix = "trained_" if mode == "trained" else ""
    t = catalogue()
    assert len(t) == 38, len(t)
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(7, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        if mode == "trained":
            g = pd.DataFrame(pool.map(v0_score, range(len(trained()))))
            g.to_csv(OUT / "trained_v0.csv", index=False)
            print(g.round(3).to_string(), flush=True)
        else:
            g = pd.DataFrame(pool.map(gate, range(len(t))))
            g["gap"] = g.here - g.notebook
            g.to_csv(OUT / "gate.csv", index=False)
            print(g.round(3).to_string(), f"\n{time.time() - t0:.0f}s", flush=True)
            assert (g.gap.abs() < .5).all(), "a model does not repeat its notebook score: do not trust the rest"
            if sys.argv[1:] == ["gate"]:
                raise SystemExit
        jobs = [(l, range(s, s + CHUNK), mode) for l in reversed(range(len(LEVELS))) for s in range(0, TRACKS, CHUNK)]
        rows = [r for part in pool.map(test, jobs) for r in part]
    d = pd.DataFrame(rows, columns="algorithm seed view level track valley success next_flag steps vs_planner".split())
    d.to_csv(OUT / (prefix + "runs.csv"), index=False, float_format="%.4f")
    per_model = d.groupby(["view", "level", "algorithm", "seed"])[["success", "next_flag", "steps", "vs_planner"]].mean()
    s = per_model.groupby(["view", "level", "algorithm"]).agg(["mean", "std", "min", "max"])
    s.columns = ["_".join(c) for c in s.columns]
    s.reset_index().to_csv(OUT / (prefix + "summary.csv"), index=False, float_format="%.4f")
    for view in s.index.unique("view"):
        for what in ("success", "vs_planner"):
            print(f"\n{what}, view {view}\n" + s.loc[view][what + "_mean"].unstack("level").round(2).to_string())
    print(f"{time.time() - t0:.0f}s")
