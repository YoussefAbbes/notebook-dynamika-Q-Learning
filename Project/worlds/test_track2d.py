"""Checks for track2d.py: python test_track2d.py (plain asserts, prints the per-level table)."""
import os
from dataclasses import replace
os.environ.setdefault("NUMBA_NUM_THREADS", "3")        # 4 levels run side by side
import warnings
from concurrent.futures import ProcessPoolExecutor

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

from track2d import LEVELS, TRAIN_LEVELS, TRAIN_SEEDS, VAL_SEEDS, Track2DEnv, blind_rule, evaluate, make_track, plan, rollout


def same_as_v0():
    """Level 0, both views, against the real MountainCar-v0: random actions, then the blind rule so episodes finish."""
    assert make_track(0).limit == gym.spec("MountainCar-v0").max_episode_steps      # .unwrapped below hides the real limit
    real, rng, steps, finished = gym.make("MountainCar-v0").unwrapped, np.random.default_rng(0), 0, 0
    raw, valley = Track2DEnv(0, view="raw"), Track2DEnv(0, view="valley")
    assert np.allclose(raw.observation_space.low, real.low) and np.allclose(raw.observation_space.high, real.high)
    for episode in range(40):
        o = real.reset(seed=episode)[0]
        for env in (raw, valley):
            assert np.allclose(o, env.reset(seed=episode)[0], atol=1e-6)
        for _ in range(200):
            a = int(rng.integers(3)) if episode < 20 else int(blind_rule(o[None])[0])
            o, r, done, *_ = real.step(a)
            for env in (raw, valley):
                o2, r2, done2, *_ = env.step(a)
                assert np.allclose(o, o2, atol=1e-6) and (r, done) == (r2, done2), (episode, o, o2)
            steps += 1
            if done:
                finished += 1
                break
    assert finished == 20
    return f"level 0 = MountainCar-v0 (raw and valley view) on {steps} steps, {finished} finished episodes"


def training_tracks():
    """Training tracks: valid env, repeatable, all training levels, never a test track or a held-out level."""
    env = gym.make("MountainCarTrainTracks-v0").unwrapped
    check_env(env, skip_render_check=True)
    seen = []
    for run in range(2):
        env.reset(seed=7)
        seen.append([])
        for _ in range(300):
            o, info = env.reset()
            seen[run].append((env.track.level, env.track.seed, info["valley"], float(o[0])))
    levels, seeds, valleys, _ = zip(*seen[0])
    assert seen[0] == seen[1] and set(levels) == set(TRAIN_LEVELS) and set(valleys) == set(range(5)), set(levels)
    assert min(seeds) >= 1000 and not set(TRAIN_SEEDS) & (set(VAL_SEEDS) | set(range(20))) and not set(VAL_SEEDS) & set(range(20))
    assert max(TRAIN_LEVELS) == 4
    return f"training tracks: {len(set(zip(levels, seeds)))} different tracks in 300 resets, levels {sorted(set(levels))}"


def check_level(case):
    level, engine = case
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for view in ("raw", "valley", "clipped"):
            check_env(gym.make("MountainCarTracks-v0", level=level, view=view, engine=engine).unwrapped, skip_render_check=True)
    notes = {str(w.message)[:90] for w in caught}

    assert make_track(level, 3, engine) == make_track(level, 3, engine)
    assert level == 0 or make_track(level, 3).knots_x != make_track(level, 4).knots_x
    t = make_track(level, 0, engine)
    x = np.linspace(-1.2, t.flags[-1], 5001)
    assert np.abs(np.gradient(t.height(x), x) - t.slope(x))[1:-1].max() < 0.02      # slope is the derivative of height

    # the batched rollout and the Gymnasium env must tell the same story
    env = Track2DEnv(level, 0, "raw", engine)
    o, _ = env.reset(seed=2_000_000, options={"valley": len(t.starts) - 1})
    run, done, cut = rollout(t, blind_rule, "raw", [env.x]), False, False
    while not (done or cut):
        o, _, done, cut, info = env.step(int(blind_rule(o[None])[0]))
    assert (info["steps"], done, info["flags"]) == (run["steps"][0], run["reached"][0], run["flags"][0]), info
    env.track = replace(t, limit=5)
    env.reset(seed=0)
    assert [env.step(1)[2:4] for _ in range(5)] == [(False, False)] * 4 + [(False, True)]     # limit = truncation

    n, steps = len(t.starts), []
    for seed in range(20):                             # solvable from every valley, and every hill needs a swing
        t = make_track(level, seed, engine)
        tops, floors = np.array(t.knots_h[2:-1:2]), np.array(t.knots_h[1:-2:2])
        assert (np.diff(tops) > .03).all() and (np.diff(tops - floors) > 0).all(), "every hill higher, every climb longer"
        x0 = np.concatenate([np.linspace(*s, 5) for s in t.starts])
        best, right = rollout(t, plan(t), "raw", x0), rollout(t, lambda o: np.full(len(o), 2), "raw", x0)
        assert best["reached"].all(), (level, seed)
        assert (right["flags"] == np.repeat(np.arange(n), 5)).all(), "holding right must not clear a single hill"
        steps.append(best["steps"])
    assert t.limit >= (2.5 if level else 1.9) * np.max(steps), (level, t.limit, np.max(steps))

    v0 = plan(make_track(0))                           # near-best v0 player: stand-in for a well trained v0 model
    scores = [evaluate(policy, level, engine=engine, view=view, episodes=10)
              for policy, view in ((blind_rule, "raw"), (v0, "valley"), (v0, "raw"))]
    again = [evaluate(v0, level, seeds=[1], engine=engine, episodes=10) for _ in range(2)]
    assert repr(again[0]) == repr(again[1])            # deterministic (repr: nan equals nan)
    return case, np.mean(steps), np.max(steps), t.limit, scores, notes


if __name__ == "__main__":
    print(same_as_v0(), flush=True)
    print(training_tracks(), flush=True)
    cases = [(6, None), (5, None), (4, None), (3, None), (2, None), (1, None), (1, 0.6), (0, None)]
    with ProcessPoolExecutor(4) as pool:
        results = sorted(pool.map(check_level, cases), key=lambda r: (r[0][0], -(r[0][1] or LEVELS[r[0][0]]["engine"])))
    print("planner: 20 seeds, every valley. Others: 5 seeds. success / clears the next hill / steps on successes / steps divided by planner steps")
    print(f"{'level':30}{'planner mean, max':>19}{'limit':>7}" + "".join(f"{n:>27}" for n in ("blind rule", "v0 player, valley view", "v0 player, raw view")))
    for (level, engine), mean, worst, limit, scores, _ in results:
        name = f"{level} {LEVELS[level]['name']}" + (f" ({engine:.0%})" if engine else "")
        print(f"{name:30}{mean:>13.0f}, {worst:4}{limit:>7}" + "".join(
            f"{s['success']:>10.0%} {s['next_flag']:>5.0%} {s['steps']:>5.0f} {s['vs_planner']:>4.2f}" for s in scores))
    print("check_env passed for every level and both views. Its warnings:", set().union(*(r[-1] for r in results)) or "none")
