"""2D test tracks: Mountain Car with more hills, for models ALREADY trained on MountainCar-v0 (no training here).

Same rules as v0: 3 actions (0 left, 1 nothing, 2 right), reward -1 per step, observation = (position, speed).
Level 0 is MountainCar-v0 itself. Every other track climbs, adds an element and weakens the engine; same level + seed = same track.
Cars start at rest in every valley, not only the first: a car that rolls over a hilltop already has the energy for the next hill,
so on a climbing track it could simply hold right to the end. From rest, every hill has to be earned by swinging.

    scores = evaluate(policy, level=3)          # every valley of five tracks, from rest
    env = gymnasium.make("MountainCarTracks-v0", level=3, seed=0, view="valley")
"""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import gymnasium as gym
import numpy as np
from numba import njit, prange

PUSH, GRAVITY, VMAX, WALL = 0.001, 0.0025, 0.07, -1.2
SPACING = 2 * np.pi / 3        # distance between two hilltops in v0
FLAG_GAP = np.pi / 6 - 0.5     # v0 plants its flag this far before the hilltop

ICE, GRIP = 1 / 30, .15       # same ice as in the 3D worlds: surface value of full ice, share of the push left on it

# Every track climbs: each hilltop stands `step` higher than the last one, each valley floor `lift` higher.
# steep: width of the way up, long: width of the way down (1 = v0). Elements start at the second hill and grow along the track.
BASE = dict(hills=1, step=0., lift=0., steep=1., long=1., bumps=0., mud=0., ice=0., wind=0., engine=1.)
LEVELS = [BASE | level for level in (
    dict(name="Original hill", blurb="The exact MountainCar-v0 hill the models were trained on."),
    dict(name="Stepping up", blurb="Four smooth hills, each one taller than the last.",
         hills=4, step=.11, lift=.03, engine=.9),
    dict(name="Steep faces", blurb="Five hills with a steep way up and a long way down.",
         hills=5, step=.12, lift=.04, steep=.72, long=1.2, engine=.85),
    dict(name="Mud hollows", blurb="Five hills. Mud beside every valley floor eats the speed of each swing.",
         hills=5, step=.09, lift=.045, steep=.88, long=1.1, mud=.012, engine=.8),
    dict(name="Ice climbs", blurb="Five hills with ice on the way up, where the wheels spin.",
         hills=5, step=.12, lift=.05, steep=.85, long=1.1, ice=.45, engine=.75),
    dict(name="Headwind", blurb="Six hills, a weak engine, and wind blowing the car back near every top.",
         hills=6, step=.1, lift=.05, steep=.9, long=1.1, wind=.0003, engine=.65),
    dict(name="Gauntlet", blurb="Seven hills with steep faces, bumps, mud, ice and wind, and the weakest engine.",
         hills=7, step=.1, lift=.055, steep=.85, long=1.15, bumps=.02, mud=.006, ice=.3, wind=.0002, engine=.6),
)]


@dataclass(frozen=True)        # tuples only, so a track can be used as a cache key
class Track:
    level: int
    seed: int
    name: str
    blurb: str
    knots_x: tuple             # hilltop, valley, hilltop, ..., last hilltop, and a tail that is only drawn
    knots_h: tuple
    bumps: tuple               # (centre, half width, height)
    muds: tuple                # (from, to, share of the speed lost per step); a negative share is ice
    winds: tuple               # (from, to, push to the left)
    engine: float
    starts: tuple              # one (lowest, highest) start position per valley, as far from the floor as in v0
    limit: int

    @property
    def tops(self):            # hilltops, the first one (left of the wall) included
        return np.array(self.knots_x[0:-1:2])

    @property
    def flags(self):           # one flag per hill; the last one ends the episode
        return self.tops[1:] - FLAG_GAP

    @property
    def start(self):
        return self.starts[0]

    def _piece(self, x):
        kx, kh = np.array(self.knots_x), np.array(self.knots_h)
        i = np.clip(np.searchsorted(kx, x, "right") - 1, 0, len(kx) - 2)
        length = kx[i + 1] - kx[i]
        return kh[i], kh[i + 1] - kh[i], length, np.pi * np.clip((x - kx[i]) / length, 0, 1)

    def height(self, x):
        x = np.asarray(x, float)
        h0, rise, _, t = self._piece(x)
        c, w, a = np.reshape(self.bumps, (-1, 3)).T
        bumps = a * (1 + np.cos(np.pi * np.clip((x[..., None] - c) / w, -1, 1))) / 2
        return h0 + rise * (1 - np.cos(t)) / 2 + bumps.sum(-1)

    def slope(self, x):
        x = np.asarray(x, float)
        _, rise, length, t = self._piece(x)
        c, w, a = np.reshape(self.bumps, (-1, 3)).T
        bumps = a * np.pi / (2 * w) * np.sin(np.pi * np.clip((x[..., None] - c) / w, -1, 1))
        return rise * np.pi / (2 * length) * np.sin(t) - bumps.sum(-1)

    def mud(self, x):
        x = np.asarray(x, float)[..., None]
        lo, hi, m = np.reshape(self.muds, (-1, 3)).T
        return (((x >= lo) & (x <= hi)) * m).sum(-1)

    def wind(self, x):
        x = np.asarray(x, float)[..., None]
        lo, hi, f = np.reshape(self.winds, (-1, 3)).T
        return (((x >= lo) & (x <= hi)) * f).sum(-1)

    def move(self, x, v, action):
        """One physics step -> new position, new speed, finished?"""
        m = self.mud(x)
        push = PUSH * self.engine * (1 - (1 - GRIP) * np.clip(-m / ICE, 0, 1))
        v = np.clip(v + (np.asarray(action) - 1) * push - self.wind(x) - GRAVITY * self.slope(x), -VMAX, VMAX)
        v = v * (1 - np.maximum(m, 0))
        x = np.maximum(x + v, WALL)
        v = np.where((x <= WALL) & (v < 0), 0.0, v)
        return x, v, (x >= self.flags[-1]) & (v >= 0)

    def valley(self, x):
        return np.clip(np.searchsorted(self.tops, x, "right") - 1, 0, len(self.tops) - 2)

    def observe(self, x, v, view):
        if view != "raw":      # stretch the current valley onto the v0 valley: hilltop -pi/2, floor -pi/6, hilltop pi/6
            i, k = self.valley(x), np.array(self.knots_x)
            top, floor, end = k[2 * i], k[2 * i + 1], k[2 * i + 2]
            x = -np.pi / 6 + (x - floor) / np.where(x < floor, floor - top, end - floor) * SPACING / 2
            if view == "clipped":
                x = np.maximum(x, WALL)     # v0 has a wall here: its models never saw anything further left
        return np.stack([x, v], -1).astype(np.float32)

    def flags_reached(self, farthest):
        """Flags at or left of the farthest point. A car that starts in valley i (0 = first) has i of them behind it from the start."""
        return (np.asarray(farthest)[..., None] >= self.flags).sum(-1)


def make_track(level, seed=0, engine=None):
    """engine overrides the level's engine power, e.g. make_track(5, engine=0.7)."""
    p, rng, half = LEVELS[level], np.random.default_rng([level, seed]), SPACING / 2
    n = p["hills"]
    vary = lambda amount: 1 + rng.uniform(-amount, amount, n) * (np.arange(n) > 0)      # the first hill keeps the v0 shape
    up, down = half * np.where(np.arange(n) > 0, p["steep"], 1) * vary(.1), half * np.where(np.arange(n) > 0, p["long"], 1) * vary(.1)
    floors = -1 / 3 + p["lift"] * np.arange(n)
    peaks = 1 / 3 + (p["step"] * np.arange(n) + rng.uniform(-.02, .02, n)) * (np.arange(n) > 0)
    kx, kh = [-np.pi / 2], [1 / 3]
    for i in range(n):
        kx += [kx[-1] + down[i], kx[-1] + down[i] + up[i]]
        kh += [floors[i], peaks[i]]
    kx.append(kx[-1] + half)
    kh.append(peaks[-1] - 2 / 3)
    bumps, muds, winds = [], [], []
    for i in range(1, n):
        lo, top, size = kx[2 * i + 1], kx[2 * i + 2], .6 + .4 * i / (n - 1)             # floor and top of climb i, elements at 60 to 100 %
        if p["bumps"]:
            bumps.append((lo + (top - lo) * rng.uniform(.3, .4), .12, p["bumps"] * size))
        if p["mud"]:
            w = rng.uniform(.18, .28) * size
            muds.append((lo - w, lo + w * .8, p["mud"]))
        if p["ice"]:
            a = lo + (top - lo) * rng.uniform(.35, .45)
            muds.append((a, a + (top - lo) * p["ice"] * size, -ICE))
        if p["wind"]:
            winds.append((lo + (top - lo) * .55, top, p["wind"] * size))
    as_tuple = lambda values: tuple(float(z) for z in values)
    return Track(level, seed, p["name"], p["blurb"], as_tuple(kx), as_tuple(kh), tuple(map(as_tuple, bumps)), tuple(map(as_tuple, muds)),
                 tuple(map(as_tuple, winds)), float(engine or p["engine"]),
                 tuple(as_tuple((f + np.pi / 6 - .6, f + np.pi / 6 - .4)) for f in kx[1:-1:2]), 1500 if n > 1 else 200)      # 200 = MountainCar-v0; the longer tracks need more


class Track2DEnv(gym.Env):
    metadata = {"render_modes": []}

    """Every episode starts at rest in one valley, drawn at random; reset(options={"valley": 0}) picks it (0 = first)."""

    def __init__(self, level=0, seed=0, view="valley", engine=None):
        assert view in ("valley", "clipped", "raw"), view
        self.track, self.view = make_track(level, seed, engine), view
        low, high = (WALL, self.track.flags[-1] + 0.1) if view == "raw" else (WALL if view == "clipped" else -np.pi / 2, 0.6)
        self.observation_space = gym.spaces.Box(np.array([low, -VMAX], np.float32), np.array([high, VMAX], np.float32))
        self.action_space = gym.spaces.Discrete(3)

    def _result(self):
        x = float(self.x)
        return self.track.observe(self.x, self.v, self.view), dict(
            flags=int(self.track.flags_reached(self.farthest)), valley=int(self.track.valley(x)), x=x, steps=self.steps)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        starts, valley = self.track.starts, (options or {}).get("valley")
        if valley is None:
            valley = int(self.np_random.integers(len(starts))) if len(starts) > 1 else 0
        self.x, self.v, self.steps = self.np_random.uniform(*starts[valley]), 0.0, 0
        self.farthest = self.x
        return self._result()

    def step(self, action):
        assert self.action_space.contains(action), action
        self.x, self.v, done = self.track.move(self.x, self.v, action)
        self.steps, self.farthest = self.steps + 1, max(self.farthest, self.x)
        obs, info = self._result()
        return obs, -1.0, bool(done), not done and self.steps >= self.track.limit, info


# Tracks for training on varied hills, never mixed with the test (levels 1 to 6, seeds 0 to 19):
# learn on TRAIN_SEEDS, choose settings and checkpoints on VAL_SEEDS, and keep levels 5 and 6 out of both.
TRAIN_LEVELS, TRAIN_SEEDS, VAL_SEEDS = (0, 1, 2, 3, 4), range(1_000, 11_000), range(500, 520)


class TrainTracksEnv(Track2DEnv):
    """A new random training track at every reset, start at rest in a random valley."""

    def __init__(self, view="clipped"):
        super().__init__(0, 0, view)
        assert view != "raw", "raw positions differ from track to track"

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._np_random, self._np_random_seed = gym.utils.seeding.np_random(seed)
        self.track = make_track(int(self.np_random.choice(TRAIN_LEVELS)), int(self.np_random.integers(TRAIN_SEEDS.start, TRAIN_SEEDS.stop)))
        return super().reset(options=options)


for _name, _env in (("MountainCarTracks-v0", Track2DEnv), ("MountainCarTrainTracks-v0", TrainTracksEnv)):
    if _name not in gym.registry:
        gym.register(_name, entry_point=_env)


def blind_rule(obs):
    """Push the way the car already moves (right if still). Never looks at the position."""
    return np.where(obs[:, 1] < 0, 0, 2)


@njit(parallel=True, cache=True)
def _sweep(J, cell, p, q, done, nv):
    """One round of dynamic programming: steps to go = 1 + steps to go from the best next state."""
    new, change = np.empty_like(J), 0.0
    for s in prange(J.size):
        best = np.inf
        for a in range(3):
            c, i, j = cell[a, s], p[a, s], q[a, s]
            ahead = 0.0 if done[a, s] else ((1 - i) * ((1 - j) * J[c] + j * J[c + 1])
                                            + i * ((1 - j) * J[c + nv] + j * J[c + nv + 1]))
            best = min(best, 1 + ahead)
        new[s] = best
        change = max(change, abs(best - J[s]))
    return new, change


@lru_cache(maxsize=32)
def plan(track, nv=281, per_unit=200):
    """Near-best policy, from dynamic programming on a (position, speed) grid. It takes RAW observations."""
    end = track.flags[-1]
    nx = int(per_unit * (end - WALL)) + 1

    def locate(x, v):          # grid cell and place inside it
        i, j = (np.minimum(x, end) - WALL) / (end - WALL) * (nx - 1), (v + VMAX) / (2 * VMAX) * (nv - 1)
        ci, cj = np.clip(i.astype(int), 0, nx - 2), np.clip(j.astype(int), 0, nv - 2)
        return ci * nv + cj, i - ci, j - cj

    def look(x, v):            # where each of the 3 actions leads
        nxt = [track.move(x, v, a) for a in range(3)]
        x2, v2, done = (np.stack(z) for z in zip(*nxt))
        return *locate(x2, v2), done

    x, v = (g.ravel() for g in np.meshgrid(np.linspace(WALL, end, nx), np.linspace(-VMAX, VMAX, nv), indexing="ij"))
    cell, p, q, done = look(x, v)
    grid, J = (cell.astype(np.int32), p.astype(np.float32), q.astype(np.float32), done), np.zeros(nx * nv, np.float32)
    for _ in range(4000):
        J, change = _sweep(J, *grid, nv)
        if change < 1e-3:
            break

    def policy(obs):
        c, p, q, done = look(obs[:, 0].astype(float), obs[:, 1].astype(float))
        ahead = (1 - p) * ((1 - q) * J[c] + q * J[c + 1]) + p * ((1 - q) * J[c + nv] + q * J[c + nv + 1])
        return np.where(done, 0, ahead).argmin(0)
    return policy


def rollout(track, policy, view, x0):
    """Drive a batch of cars, one per start position. Returns positions [T+1,B], actions [T,B], steps, reached, flags."""
    x, v = np.array(x0, float), np.zeros(len(x0))
    steps, live = np.full(len(x), track.limit), np.ones(len(x), bool)
    xs, actions = [x], []
    for t in range(track.limit):
        a = np.asarray(policy(track.observe(x, v, view)))
        x2, v2, done = track.move(x, v, a)
        x, v = np.where(live, x2, x), np.where(live, v2, v)
        xs.append(x)
        actions.append(a)
        steps[live & done] = t + 1
        live = live & ~done
        if not live.any():
            break
    xs = np.array(xs)
    return dict(x=xs, actions=np.array(actions), steps=steps, reached=~live, flags=track.flags_reached(xs.max(0)))


def start_points(track, valley, episodes=20):
    """The team's test starts (seeds 2_000_000, ...), moved to the given valley. Start i in the first valley equals v0's."""
    return np.array([np.random.default_rng(2_000_000 + i).uniform(*track.starts[valley]) for i in range(episodes)])


@lru_cache(maxsize=64)
def _best_steps(track, episodes):
    return rollout(track, plan(track), "raw", np.concatenate([start_points(track, i, episodes) for i in range(len(track.starts))]))["steps"]


def drive(policy, track, view="valley", episodes=20):
    """Every valley of one track, from rest, all cars at once. Per car: reached the last flag, climbed the hill in front of it, steps,
    steps / near-best steps (a failure counts as the full limit), start valley."""
    n = len(track.starts)
    valley = np.repeat(np.arange(n), episodes)
    run = rollout(track, policy, view, np.concatenate([start_points(track, i, episodes) for i in range(n)]))
    return run["reached"], run["flags"] > valley, run["steps"], run["steps"] / _best_steps(track, episodes), valley


def evaluate(policy, level, seeds=range(5), view="valley", episodes=20, engine=None):
    """policy: observations [B,2] -> actions [B]. Every valley of every track, from rest.
    success: share of cars at the last flag. next_flag: share that at least climbs the hill in front of it. steps: on successes.
    vs_planner: steps / near-best steps, a failure counts as the full limit. valleys: success per start valley."""
    runs = [drive(policy, make_track(level, seed, engine), view, episodes) for seed in seeds]
    reached, nxt, steps, ratio, valley = (np.concatenate(z) for z in zip(*runs))
    return dict(success=float(reached.mean()), next_flag=float(nxt.mean()), steps=float(steps[reached].mean()) if reached.any() else float("nan"),
                vs_planner=float(ratio.mean()), valleys=[float(reached[valley == i].mean()) for i in range(valley.max() + 1)])


def export(path=Path(__file__).parent / "viewer/data/tracks.json", seed=0):
    """One track per level. Recorded drives, all from rest: the planner from every valley, the blind rule from the first."""
    r = lambda z, d=5: np.round(z, d).tolist()
    tracks = []
    for level in range(len(LEVELS)):
        t = make_track(level, seed)
        x = np.linspace(WALL, t.tops[-1] + 0.1, 1200)
        paths = []
        for actor, policy, valley in [("planner", plan(t), i) for i in range(len(t.starts))] + [("blind rule", blind_rule, 0)]:
            run = rollout(t, policy, "raw", [np.mean(t.starts[valley])])
            paths.append(dict(actor=actor, valley=valley, x=r(run["x"][:, 0]), actions=run["actions"][:, 0].tolist(),
                              flags=int(run["flags"][0]), steps=int(run["steps"][0]), reached=bool(run["reached"][0])))
        tracks.append(dict(level=level, seed=seed, name=t.name, blurb=t.blurb, engine=t.engine, limit=t.limit, wall=WALL,
                           x=r(x), h=r(t.height(x)), slope=r(t.slope(x)), mud=r(t.mud(x)), muds=t.muds, winds=t.winds,
                           knots_x=t.knots_x, knots_h=t.knots_h, bumps=t.bumps, start=t.start, starts=t.starts,
                           flags=t.flags.tolist(), flags_behind=0, paths=paths))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(push=PUSH, gravity=GRAVITY, vmax=VMAX, ice=ICE, grip=GRIP, tracks=tracks)), encoding="utf-8")


if __name__ == "__main__":
    export()
