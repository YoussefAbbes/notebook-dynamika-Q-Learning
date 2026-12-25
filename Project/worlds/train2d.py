"""Fine-tune V2 PPO and DQN-optimized models on varied 2D tracks (MountainCarTrainTracks-v0).

Strict data hygiene:
- Trains ONLY on MountainCarTrainTracks-v0 (levels 0..4, seeds 1,000..10,999, view="clipped").
- Validates ONLY via track2d.evaluate(..., level in 1..4, seeds=VAL_SEEDS, view="clipped", episodes=5).
- NEVER touches test seeds 0..19 or held-out levels 5 (Headwind) and 6 (Gauntlet).
- Continues from V2 weights (+ VecNormalize stats for PPO) with the same training seeds.
- Saves models in the exact V2 formats compatible with eval2d.py (including weights_only=True for .pt).
"""
import argparse
import csv
import json
import math
import os
import pickle
import random
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from track2d import LEVELS, VAL_SEEDS, Track2DEnv, TrainTracksEnv, _best_steps, evaluate, make_track, rollout, start_points

VAL_LEVELS = (1, 2, 3, 4)
_VAL_CACHE = {}


def _clean_json(obj):
    """Replace NaN/Inf floats with None so json.dumps(..., allow_nan=False) always emits valid JSON."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    return obj


def _make_train_env(tracks_mode: str):
    if tracks_mode == "varied":
        return TrainTracksEnv(view="clipped")
    if tracks_mode == "original":
        return Track2DEnv(0, 0, view="clipped")
    raise ValueError(f"Unknown tracks mode: {tracks_mode}")


def _prepare_val_suite(episodes: int, cache_path: Path = None):
    """Build VAL tracks (levels 1..4 x VAL_SEEDS) and cache their exact DP _best_steps once.

    track2d._best_steps has lru_cache(maxsize=64) while 4 levels x 20 VAL_SEEDS = 80 tracks,
    so calling track2d.evaluate() repeatedly evicts the cache and recomputes DP every eval.
    Precomputing the exact same _best_steps once (and caching to disk) keeps every VAL eval <1s
    while staying numerically identical to track2d.evaluate(..., view='clipped').
    """
    key = (int(episodes), str(cache_path) if cache_path else "")
    if key in _VAL_CACHE:
        return _VAL_CACHE[key]

    saved_best = {}
    if cache_path is not None and cache_path.exists():
        saved_best = dict(np.load(cache_path))

    suite = []
    dirty = False
    for lv in VAL_LEVELS:
        lv_items = []
        for s in VAL_SEEDS:
            tr = make_track(lv, s)
            n = len(tr.starts)
            valley = np.repeat(np.arange(n), episodes)
            x0 = np.concatenate([start_points(tr, i, episodes) for i in range(n)])
            k = f"l{lv}_s{s}_e{episodes}"
            if k in saved_best:
                best = saved_best[k]
            else:
                best = np.asarray(_best_steps(tr, episodes), dtype=np.int64)
                saved_best[k] = best
                dirty = True
            lv_items.append((tr, x0, valley, best))
        suite.append((lv, lv_items))

    if dirty and cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **saved_best)
        os.replace(tmp, cache_path)

    _VAL_CACHE[key] = suite
    return suite


class StandardQNet(nn.Module):
    """Exact V2 QNetwork architecture (2 -> 256 -> 256 -> 3) matching eval2d.Standard."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FastQActor:
    """Zero-overhead NumPy forward mirror of StandardQNet for fast CPU rollout inference."""

    def __init__(self, model: StandardQNet):
        self.w, self.b = [], []
        self.sync(model)

    def sync(self, model: StandardQNet):
        ws, bs = [], []
        for layer in model.net:
            if isinstance(layer, nn.Linear):
                ws.append(layer.weight.detach().cpu().numpy().T.copy())
                bs.append(layer.bias.detach().cpu().numpy().copy())
        self.w, self.b = ws, bs

    def act_scalar(self, obs: np.ndarray) -> int:
        x = np.asarray(obs, dtype=np.float32)
        for i in range(len(self.w) - 1):
            x = np.maximum(0.0, x @ self.w[i] + self.b[i])
        return int(np.argmax(x @ self.w[-1] + self.b[-1]))

    def act_batch(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        for i in range(len(self.w) - 1):
            x = np.maximum(0.0, x @ self.w[i] + self.b[i])
        return np.argmax(x @ self.w[-1] + self.b[-1], axis=1)


class ReplayBuffer2D:
    """Uniform replay buffer storing true termination (never truncation) for proper bootstrapping."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, 2), dtype=np.float32)
        self.next_obs = np.zeros((capacity, 2), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.pos
        self.obs[i] = obs
        self.next_obs[i] = next_obs
        self.actions[i] = int(action)
        self.rewards[i] = float(reward)
        self.terminated[i] = float(terminated)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.actions[idx]).unsqueeze(1),
            torch.from_numpy(self.rewards[idx]).unsqueeze(1),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.terminated[idx]).unsqueeze(1),
        )


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_val_tracks(policy_fn, episodes: int = 5, val_cache_path: Path = None) -> dict:
    """Evaluate strictly on levels 1..4 with VAL_SEEDS and view='clipped' (identical to track2d.evaluate)."""
    suite = _prepare_val_suite(episodes, cache_path=val_cache_path)
    per_level = {}
    for lv, lv_items in suite:
        reached_l, nxt_l, steps_l, ratio_l = [], [], [], []
        for tr, x0, valley, best in lv_items:
            run = rollout(tr, policy_fn, "clipped", x0)
            reached_l.append(run["reached"])
            nxt_l.append(run["flags"] > valley)
            steps_l.append(run["steps"])
            ratio_l.append(run["steps"] / best)
        reached = np.concatenate(reached_l)
        nxt = np.concatenate(nxt_l)
        steps = np.concatenate(steps_l)
        ratio = np.concatenate(ratio_l)
        st_val = float(steps[reached].mean()) if reached.any() else None
        per_level[LEVELS[lv]["name"]] = {
            "level": lv,
            "success": float(reached.mean()),
            "next_flag": float(nxt.mean()),
            "steps": st_val,
            "vs_planner": float(ratio.mean()),
        }
    vals = list(per_level.values())
    valid_steps = [v["steps"] for v in vals if v["steps"] is not None]
    return {
        "mean_success": float(np.mean([v["success"] for v in vals])),
        "mean_steps": float(np.mean(valid_steps)) if valid_steps else None,
        "mean_vs_planner": float(np.mean([v["vs_planner"] for v in vals])),
        "per_level": per_level,
    }


def _append_eval_csv(csv_path: Path, step: int, ev: dict, elapsed_s: float) -> None:
    write_hdr = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        cols = ["timesteps", "mean_success", "mean_steps", "mean_vs_planner", "elapsed_s", "per_level_json"]
        w = csv.DictWriter(f, fieldnames=cols)
        if write_hdr:
            w.writeheader()
        w.writerow({
            "timesteps": int(step),
            "mean_success": f"{ev['mean_success']:.6f}",
            "mean_steps": "" if ev["mean_steps"] is None else f"{ev['mean_steps']:.4f}",
            "mean_vs_planner": f"{ev['mean_vs_planner']:.6f}",
            "elapsed_s": f"{elapsed_s:.2f}",
            "per_level_json": json.dumps(_clean_json(ev["per_level"]), allow_nan=False),
        })


def _is_better(cur: dict, best_ratio: float) -> bool:
    return cur["mean_vs_planner"] < best_ratio - 1e-9


def _save_dqn_weights_only_safe(path: Path, model: StandardQNet, meta: dict) -> None:
    """Save in exact V2 best_model.pt format readable with torch.load(..., weights_only=True)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "architecture": "standard",
        "algorithm": str(meta["algorithm"]),
        "train_seed": int(meta["train_seed"]),
        "timesteps": int(meta["timesteps"]),
        "gamma": float(meta["gamma"]),
        "val_vs_planner": float(meta["val_vs_planner"]),
        "val_success": float(meta["val_success"]),
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def train_dqn(args: argparse.Namespace) -> dict:
    """Continue V2 DQN optimized weights on varied or original 2D tracks (plain DQN target by default)."""
    set_seeds(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_csv = out_dir / "eval_trace.csv"
    best_path = out_dir / "best_model.pt"
    last_path = out_dir / "last_model.pt"
    summary_path = out_dir / "summary.json"
    if any(p.exists() for p in (eval_csv, best_path, last_path, summary_path)) and not args.overwrite:
        raise FileExistsError(f"{out_dir} already contains outputs; use --overwrite or a new --out-dir.")

    v2_path = Path(args.init_dir) / "best_model.pt"
    if not v2_path.exists():
        raise FileNotFoundError(f"Missing V2 DQN weights: {v2_path}")

    ck = torch.load(v2_path, map_location="cpu", weights_only=True)
    assert ck.get("architecture", "standard") == "standard", f"Unexpected arch: {ck.get('architecture')}"
    model = StandardQNet()
    model.load_state_dict(ck["model_state_dict"])
    target = StandardQNet()
    target.load_state_dict(model.state_dict())
    target.eval()
    actor = FastQActor(model)

    base_lr = float(args.lr)
    min_lr = base_lr * float(args.lr_min_frac)
    optimizer = optim.Adam(model.parameters(), lr=base_lr)
    buf = ReplayBuffer2D(args.buffer_size)

    algo_label = f"DQN optimized (2D {args.tracks})"
    env = _make_train_env(args.tracks)
    val_cache = Path(args.val_cache) if args.val_cache else (out_dir / "val_best_steps.npz")
    _prepare_val_suite(args.val_episodes, cache_path=val_cache)
    t0 = time.perf_counter()

    # Baseline (step 0) VAL score before any fine-tuning
    ev0 = evaluate_val_tracks(actor.act_batch, episodes=args.val_episodes, val_cache_path=val_cache)
    _append_eval_csv(eval_csv, 0, ev0, time.perf_counter() - t0)
    best_ratio = ev0["mean_vs_planner"]
    best_ev = ev0
    last_ev = ev0
    best_step = 0
    _save_dqn_weights_only_safe(best_path, model, dict(
        algorithm=algo_label, train_seed=args.seed,
        timesteps=0, gamma=args.gamma, val_vs_planner=best_ratio, val_success=ev0["mean_success"],
    ))
    st0 = "n/a" if ev0["mean_steps"] is None else f"{ev0['mean_steps']:.1f}"
    print(
        f"[DQN/{args.tracks} seed {args.seed} gamma={args.gamma}] step 0 (V2 init) | "
        f"VAL success={ev0['mean_success']:.1%} | vs_planner={ev0['mean_vs_planner']:.3f} | steps={st0}",
        flush=True,
    )

    total = 0
    ep_count = 0
    next_eval = int(args.eval_every)
    last_eval_step = 0
    decay_steps = max(1, int(args.total_steps * args.exploration_fraction))
    rng = np.random.default_rng(args.seed + 77_000)

    while total < args.total_steps:
        if args.max_minutes > 0 and (time.perf_counter() - t0) >= args.max_minutes * 60.0:
            print(f"[DQN] Reached max_minutes={args.max_minutes}; stopping cleanly.", flush=True)
            break

        obs, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
        done = False
        while not done and total < args.total_steps:
            frac = min(1.0, total / decay_steps)
            eps = args.eps_start + frac * (args.eps_end - args.eps_start)
            if rng.random() < eps:
                action = int(rng.integers(3))
            else:
                action = actor.act_scalar(obs)

            next_obs, reward, terminated, truncated, _ = env.step(action)
            # Store true termination ONLY so 1,000-1,500 step time limits always bootstrap!
            buf.add(obs, action, reward, next_obs, terminated)
            obs = next_obs
            done = bool(terminated or truncated)
            total += 1

            if total >= args.learning_starts and total % args.train_freq == 0 and buf.size >= args.batch_size:
                prog = min(1.0, total / max(1, args.total_steps))
                cur_lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                for _ in range(args.gradient_steps):
                    s, a, r, ns, term = buf.sample(args.batch_size)
                    q_cur = model(s).gather(1, a)
                    with torch.no_grad():
                        if args.double_dqn:
                            na = model(ns).argmax(dim=1, keepdim=True)
                            q_nxt = target(ns).gather(1, na)
                        else:
                            # Exact plain DQN target matching V2 DQN optimized
                            q_nxt = target(ns).max(dim=1, keepdim=True).values
                        y = r + args.gamma * (1.0 - term) * q_nxt
                    loss = nn.functional.smooth_l1_loss(q_cur, y)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite DQN loss at step {total}")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                    optimizer.step()
                actor.sync(model)

            if total % args.target_update_interval == 0:
                target.load_state_dict(model.state_dict())

            if total >= next_eval:
                ev = evaluate_val_tracks(actor.act_batch, episodes=args.val_episodes, val_cache_path=val_cache)
                _append_eval_csv(eval_csv, total, ev, time.perf_counter() - t0)
                last_ev = ev
                last_eval_step = total
                if _is_better(ev, best_ratio):
                    best_ratio, best_ev, best_step = ev["mean_vs_planner"], ev, total
                    _save_dqn_weights_only_safe(best_path, model, dict(
                        algorithm=algo_label, train_seed=args.seed,
                        timesteps=total, gamma=args.gamma, val_vs_planner=best_ratio, val_success=ev["mean_success"],
                    ))
                print(
                    f"[DQN/{args.tracks} seed {args.seed} gamma={args.gamma}] step {total:,} ({time.perf_counter()-t0:.1f}s) | "
                    f"VAL success={ev['mean_success']:.1%} | vs_planner={ev['mean_vs_planner']:.3f} | "
                    f"best={best_ratio:.3f} (@{best_step:,})",
                    flush=True,
                )
                next_eval += args.eval_every
        ep_count += 1

    # Final eval + always save last_model.pt so eval2d can test both best and final models
    if total != last_eval_step:
        ev = evaluate_val_tracks(actor.act_batch, episodes=args.val_episodes, val_cache_path=val_cache)
        _append_eval_csv(eval_csv, total, ev, time.perf_counter() - t0)
        last_ev = ev
        if _is_better(ev, best_ratio):
            best_ratio, best_ev, best_step = ev["mean_vs_planner"], ev, total
            _save_dqn_weights_only_safe(best_path, model, dict(
                algorithm=algo_label, train_seed=args.seed,
                timesteps=total, gamma=args.gamma, val_vs_planner=best_ratio, val_success=ev["mean_success"],
            ))
    _save_dqn_weights_only_safe(last_path, model, dict(
        algorithm=algo_label, train_seed=args.seed,
        timesteps=total, gamma=args.gamma, val_vs_planner=last_ev["mean_vs_planner"], val_success=last_ev["mean_success"],
    ))

    summary = _clean_json({
        "algorithm": algo_label,
        "tracks": args.tracks,
        "double_dqn": bool(args.double_dqn),
        "seed": args.seed,
        "gamma": args.gamma,
        "lr": args.lr,
        "init_dir": str(args.init_dir),
        "timesteps": total,
        "episodes": ep_count,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "init_val": ev0,
        "best_step": best_step,
        "best_val": best_ev,
        "last_val": last_ev,
        "best_model_path": str(best_path),
        "last_model_path": str(last_path),
    })
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def train_ppo(args: argparse.Namespace) -> dict:
    """Continue V2 PPO weights + VecNormalize statistics on MountainCarTrainTracks-v0."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.utils import set_random_seed
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    set_seeds(args.seed)
    set_random_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_csv = out_dir / "eval_trace.csv"
    best_model_path = out_dir / "best_model.zip"
    best_norm_path = out_dir / "best_vecnormalize.pkl"
    last_model_path = out_dir / "last_model.zip"
    last_norm_path = out_dir / "last_vecnormalize.pkl"
    summary_path = out_dir / "summary.json"
    if any(p.exists() for p in (eval_csv, best_model_path, best_norm_path, last_model_path, last_norm_path, summary_path)) and not args.overwrite:
        raise FileExistsError(f"{out_dir} already contains outputs; use --overwrite or a new --out-dir.")

    init_dir = Path(args.init_dir)
    v2_model_path = init_dir / "best_model.zip"
    v2_norm_path = init_dir / "best_vecnormalize.pkl"
    if not v2_model_path.exists() or not v2_norm_path.exists():
        raise FileNotFoundError(f"Missing V2 PPO files in {init_dir}")

    def make_env_fn(rank: int):
        def _init():
            env = Monitor(_make_train_env(args.tracks))
            env.reset(seed=int(args.seed) + int(rank) * 97)
            env.action_space.seed(int(args.seed) + int(rank) * 97)
            return env
        return _init

    base_env = DummyVecEnv([make_env_fn(r) for r in range(args.n_envs)])
    train_env = VecNormalize.load(str(v2_norm_path), base_env)
    train_env.training = True
    train_env.norm_reward = False
    train_env.gamma = float(args.gamma)

    base_lr = float(args.lr)
    min_lr = base_lr * float(args.lr_min_frac)

    def lr_schedule(progress_remaining: float) -> float:
        return min_lr + float(progress_remaining) * (base_lr - min_lr)

    # Load with custom_objects to avoid cross-Python bytecode crashes on Colab->local pickled schedules
    model = PPO.load(
        str(v2_model_path),
        env=train_env,
        device="cpu",
        custom_objects={
            "learning_rate": lr_schedule,
            "lr_schedule": lr_schedule,
            "clip_range": lambda _: float(args.clip_range),
            "tensorboard_log": None,
            "gamma": float(args.gamma),
            "gae_lambda": float(args.gae_lambda),
            "ent_coef": float(args.ent_coef),
            "n_steps": int(args.n_steps),
            "batch_size": int(args.batch_size),
            "n_epochs": int(args.n_epochs),
        },
    )
    # Explicitly clear inherited Colab tensorboard_log and update rollout settings
    model.tensorboard_log = None
    model.gamma = float(args.gamma)
    model.gae_lambda = float(args.gae_lambda)
    model.ent_coef = float(args.ent_coef)
    model.n_steps = int(args.n_steps)
    model.batch_size = int(args.batch_size)
    model.n_epochs = int(args.n_epochs)
    model.learning_rate = lr_schedule
    model.lr_schedule = lr_schedule
    model.rollout_buffer = model.rollout_buffer_class(
        model.n_steps,
        model.observation_space,
        model.action_space,
        device=model.device,
        gamma=model.gamma,
        gae_lambda=model.gae_lambda,
        n_envs=model.n_envs,
    )
    for pg in model.policy.optimizer.param_groups:
        pg["lr"] = base_lr

    def make_policy(cur_model, cur_vecnorm):
        mean = cur_vecnorm.obs_rms.mean.copy()
        std = np.sqrt(cur_vecnorm.obs_rms.var + cur_vecnorm.epsilon)
        clip = float(cur_vecnorm.clip_obs)

        def _pol(obs: np.ndarray) -> np.ndarray:
            normed = np.clip((obs - mean) / std, -clip, clip).astype(np.float32)
            act, _ = cur_model.predict(normed, deterministic=True)
            return np.asarray(act, dtype=np.int64).reshape(-1)
        return _pol

    val_cache = Path(args.val_cache) if args.val_cache else (out_dir / "val_best_steps.npz")
    _prepare_val_suite(args.val_episodes, cache_path=val_cache)
    t0 = time.perf_counter()
    ev0 = evaluate_val_tracks(make_policy(model, train_env), episodes=args.val_episodes, val_cache_path=val_cache)
    _append_eval_csv(eval_csv, 0, ev0, time.perf_counter() - t0)
    state = {"best_ratio": ev0["mean_vs_planner"], "best_ev": ev0, "last_ev": ev0, "best_step": 0, "last_eval_step": 0}
    model.save(str(best_model_path))
    train_env.save(str(best_norm_path))
    st0 = "n/a" if ev0["mean_steps"] is None else f"{ev0['mean_steps']:.1f}"
    print(
        f"[PPO/{args.tracks} seed {args.seed} gamma={args.gamma}] step 0 (V2 init) | "
        f"VAL success={ev0['mean_success']:.1%} | vs_planner={ev0['mean_vs_planner']:.3f} | steps={st0}",
        flush=True,
    )

    class ValCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_eval = int(args.eval_every)

        def _on_step(self) -> bool:
            if args.max_minutes > 0 and (time.perf_counter() - t0) >= args.max_minutes * 60.0:
                print(f"[PPO] Reached max_minutes={args.max_minutes}; stopping cleanly.", flush=True)
                return False
            if self.num_timesteps >= self.next_eval:
                ev = evaluate_val_tracks(make_policy(self.model, self.training_env), episodes=args.val_episodes, val_cache_path=val_cache)
                _append_eval_csv(eval_csv, self.num_timesteps, ev, time.perf_counter() - t0)
                state["last_eval_step"] = int(self.num_timesteps)
                state["last_ev"] = ev
                if _is_better(ev, state["best_ratio"]):
                    state["best_ratio"] = ev["mean_vs_planner"]
                    state["best_ev"] = ev
                    state["best_step"] = int(self.num_timesteps)
                    self.model.save(str(best_model_path))
                    self.training_env.save(str(best_norm_path))
                print(
                    f"[PPO/{args.tracks} seed {args.seed} gamma={args.gamma}] step {self.num_timesteps:,} ({time.perf_counter()-t0:.1f}s) | "
                    f"VAL success={ev['mean_success']:.1%} | vs_planner={ev['mean_vs_planner']:.3f} | "
                    f"best={state['best_ratio']:.3f} (@{state['best_step']:,})",
                    flush=True,
                )
                self.next_eval += int(args.eval_every)
            return True

    try:
        model.learn(total_timesteps=int(args.total_steps), callback=ValCallback(), reset_num_timesteps=True, progress_bar=False)
        final_steps = int(model.num_timesteps)
        if final_steps != state["last_eval_step"]:
            ev = evaluate_val_tracks(make_policy(model, train_env), episodes=args.val_episodes, val_cache_path=val_cache)
            _append_eval_csv(eval_csv, final_steps, ev, time.perf_counter() - t0)
            state["last_ev"] = ev
            if _is_better(ev, state["best_ratio"]):
                state["best_ratio"] = ev["mean_vs_planner"]
                state["best_ev"] = ev
                state["best_step"] = final_steps
                model.save(str(best_model_path))
                train_env.save(str(best_norm_path))
        model.save(str(last_model_path))
        train_env.save(str(last_norm_path))
    finally:
        train_env.close()

    algo_label = f"PPO (2D {args.tracks})"
    summary = _clean_json({
        "algorithm": algo_label,
        "tracks": args.tracks,
        "seed": args.seed,
        "gamma": args.gamma,
        "lr": args.lr,
        "init_dir": str(args.init_dir),
        "timesteps": final_steps,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "init_val": ev0,
        "best_step": state["best_step"],
        "best_val": state["best_ev"],
        "last_val": state["last_ev"],
        "best_model_path": str(best_model_path),
        "best_vecnormalize_path": str(best_norm_path),
        "last_model_path": str(last_model_path),
        "last_vecnormalize_path": str(last_norm_path),
    })
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fine-tune V2 PPO or DQN optimized on varied 2D tracks")
    p.add_argument("--algo", choices=["ppo", "dqn"], required=True)
    p.add_argument("--tracks", choices=["varied", "original"], default="varied", help="varied=MountainCarTrainTracks-v0, original=Track2DEnv(0,0) control")
    p.add_argument("--seed", type=int, default=20261301)
    p.add_argument("--init-dir", type=str, required=True, help="V2 seed directory containing best_model.zip/pkl or best_model.pt")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--cpu-threads", type=int, default=0)

    # Shared budget & eval
    p.add_argument("--total-steps", type=int, default=2_000_000)
    p.add_argument("--eval-every", type=int, default=100_000)
    p.add_argument("--val-episodes", type=int, default=5)
    p.add_argument("--val-cache", type=str, default="", help="Optional .npz cache path for precomputed VAL DP _best_steps")
    p.add_argument("--max-minutes", type=float, default=0.0)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lr", type=float, default=1.5e-4, help="Lower fine-tuning LR (V2 PPO was 5.53e-4, DQN was 9.46e-4)")
    p.add_argument("--lr-min-frac", type=float, default=0.10)

    # PPO specifics
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--n-steps", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-epochs", type=int, default=8)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.224)
    p.add_argument("--ent-coef", type=float, default=0.015)

    # DQN specifics
    p.add_argument("--double-dqn", action="store_true", help="Off by default (plain DQN target matching V2 DQN optimized)")
    p.add_argument("--buffer-size", type=int, default=100_000)
    p.add_argument("--dqn-batch-size", dest="batch_size_dqn", type=int, default=256)
    p.add_argument("--train-freq", type=int, default=16)
    p.add_argument("--gradient-steps", type=int, default=8)
    p.add_argument("--target-update-interval", type=int, default=1_000)
    p.add_argument("--learning-starts", type=int, default=5_000)
    p.add_argument("--eps-start", type=float, default=0.20)
    p.add_argument("--eps-end", type=float, default=0.03)
    p.add_argument("--exploration-fraction", type=float, default=0.15)
    return p


def main():
    args = build_parser().parse_args()
    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
    if args.algo == "dqn":
        args.batch_size = args.batch_size_dqn
        train_dqn(args)
    else:
        train_ppo(args)


if __name__ == "__main__":
    main()
