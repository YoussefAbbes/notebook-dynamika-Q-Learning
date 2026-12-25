"""How many episodes does the monitor need, and where to put the limit? 160 episodes on seeds nobody trained, chose or monitors on.
    python calibrate_alarm.py          about 5 minutes
    python calibrate_alarm.py prepare  best routes of the first 400 monitoring episodes, for the demo and the tests"""
import sys

import numpy as np
import torch

import rl_pipeline as p


def prepare():
    for s in range(p.MONITOR_SEEDS, p.MONITOR_SEEDS + 400):
        for world in p.WORLD:
            p.monitor_episode(s, world)


@torch.no_grad()
def main():
    old, new = p.load(p.FIRST), p.load(p.STORED)
    r = np.array([[p.rollout(t, m, "clipped", x0)["steps"][0] / best for m in (old, new)] for t, x0, best in (p.monitor_episode(s, "varied") for s in range(30_000, 30_160))])
    print("mean of 160 episodes: first champion %.2f, model trained on varied tracks %.2f" % tuple(r.mean(0)))
    rng = np.random.default_rng(0)
    for n in (20, 40, 60):
        m = r[rng.integers(len(r), size=(10_000, n))].mean(1)
        for a in (1.25, 1.3, 1.35):
            print(f"{n} episodes, limit {a}: change noticed {np.mean(m[:, 0] > a):.1%}, false alarm on the good model {np.mean(m[:, 1] > a):.1%}")


if __name__ == "__main__":
    prepare() if sys.argv[1:] == ["prepare"] else main()
