"""MountainCar RL training, evaluation, and Optuna engine extracted from MountainCar_Final_A.

Preserves all Numba JIT kernels, SumTree PER, N-step returns, PPO callbacks, and both
RUN_MODE="load" and RUN_MODE="train" behaviors identically. All runtime settings come
from the notebook via configure(...).
"""
import gc
import json
import math
import os
import pickle
import random
import shutil
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from IPython.display import display
from numba import njit, prange
from optuna.pruners import MedianPruner
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from tqdm.auto import tqdm

# Default placeholders; overwritten by configure(...) from Cell 6 of the notebook
RUN_MODE = "load"
ENV_ID = "MountainCar-v0"
N_ACTIONS = 3
N_BINS_REFERENCE = 12
VALIDATION_SEED_BASE = 1_500_000
TEST_SEED_BASE = 2_000_000
N_CPU_WORKERS = max(1, min(os.cpu_count() or 2, 8))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLEANUP_HEAVY_CHECKPOINTS_AFTER_COMPLETION = True
BOOTSTRAP_TABULAR_ON_TRUNCATION = True
FORCE_RETRAIN = False
PPO_FORCE_RETRAIN = False

SAVED_DIR = Path.cwd() / "MountainCar_Complete_Training_Project_Optimized_v2"
PROJECT_DIR = SAVED_DIR
EXPERIMENTS_DIR = PROJECT_DIR / "experiments"
LOCAL_WORK_DIR = PROJECT_DIR
WORK_EXPERIMENTS_DIR = LOCAL_WORK_DIR / "experiments"
PLOTS_DIR = PROJECT_DIR / "figures"
TABLES_DIR = PROJECT_DIR / "tables"

QL_TRIAL_EPISODES = 200_000
QL_TRIAL_EVAL_EVERY = 20_000
QL_TRIAL_EVAL_EPISODES = 50
TABULAR_OPTUNA_SEEDS_PER_TRIAL = 2
DEEP_EVAL_EVERY = 25_000
DEEP_EVAL_EPISODES = 100
DEEP_FINAL_EVAL_EPISODES = 1_000
DUELING_OPTUNA_TRIALS = 12
DUELING_TRIAL_TIMESTEPS = 250_000
PPO_OPTUNA_TRIALS = 15
PPO_TRIAL_TIMESTEPS = 150_000
PPO_TIMESTEPS = 400_000
RUN_BO4_DUELING_DDQN_OPTUNA = False
RUN_BO4_PPO_OPTUNA = False

BO2_PAPER = {}
BO2_N_EVAL = 100
BO2_EVAL_STARTS = np.array([], dtype=np.float64)
PPO_PARAMS = {}

SETTINGS = (
    "RUN_MODE", "ENV_ID", "N_ACTIONS", "N_BINS_REFERENCE",
    "VALIDATION_SEED_BASE", "TEST_SEED_BASE", "N_CPU_WORKERS", "DEVICE",
    "CLEANUP_HEAVY_CHECKPOINTS_AFTER_COMPLETION", "BOOTSTRAP_TABULAR_ON_TRUNCATION",
    "FORCE_RETRAIN", "PPO_FORCE_RETRAIN",
    "SAVED_DIR", "PROJECT_DIR", "EXPERIMENTS_DIR",
    "LOCAL_WORK_DIR", "WORK_EXPERIMENTS_DIR", "PLOTS_DIR", "TABLES_DIR",
    "QL_TRIAL_EPISODES", "QL_TRIAL_EVAL_EVERY", "QL_TRIAL_EVAL_EPISODES",
    "TABULAR_OPTUNA_SEEDS_PER_TRIAL",
    "DEEP_EVAL_EVERY", "DEEP_EVAL_EPISODES", "DEEP_FINAL_EVAL_EPISODES",
    "DUELING_OPTUNA_TRIALS", "DUELING_TRIAL_TIMESTEPS",
    "PPO_OPTUNA_TRIALS", "PPO_TRIAL_TIMESTEPS", "PPO_TIMESTEPS",
    "RUN_BO4_DUELING_DDQN_OPTUNA", "RUN_BO4_PPO_OPTUNA",
)


def configure(**kwargs):
    """Synchronize notebook runtime settings, paths, budgets, and switches into mc_engine."""
    g = globals()
    unknown = [k for k in kwargs if k not in g]
    if unknown:
        raise KeyError(f"Unknown mc_engine setting(s): {unknown}")
    for k, v in kwargs.items():
        g[k] = v


def require_saved_result(path):
    """In "load" mode, stop with a clear message if a saved result is missing."""
    if RUN_MODE == "load" and not Path(path).exists():
        raise FileNotFoundError(
            f"Saved result missing: {Path(path).relative_to(PROJECT_DIR).as_posix()}. "
            'Restore the results folder or set RUN_MODE = "train".'
        )


# ==================== CORE ENVIRONMENT, HELPERS & EVALUATORS ====================
# Environment, saving helpers, compiled physics and the evaluation functions
def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_random_seed(seed)


def make_env(seed=None, render_mode=None):
    env = gym.make(ENV_ID, render_mode=render_mode)
    if seed is not None:
        env.reset(seed=int(seed))
        env.action_space.seed(int(seed))
    return env

_tmp_env = make_env()
OBS_LOW = _tmp_env.observation_space.low.astype(np.float64)
OBS_HIGH = _tmp_env.observation_space.high.astype(np.float64)
_tmp_env.close()

MC_FORCE = 0.001
MC_GRAVITY = 0.0025
MC_POS_MIN = -1.2
MC_POS_MAX = 0.6
MC_VEL_MAX = 0.07
MC_GOAL_POS = 0.5
MC_MAX_STEPS = 200


def discretize_state(observation, n_bins=None):
    if n_bins is None:
        n_bins = N_BINS_REFERENCE
    obs = np.asarray(observation, dtype=np.float64)
    idx = np.floor((obs - OBS_LOW) / (OBS_HIGH - OBS_LOW) * n_bins).astype(int)
    idx = np.clip(idx, 0, n_bins - 1)
    return int(idx[0]), int(idx[1])


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    os.replace(tmp, path)


def read_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def work_dir_for(drive_dir: Path) -> Path:
    drive_dir = Path(drive_dir)
    if LOCAL_WORK_DIR == PROJECT_DIR:
        return ensure_dir(drive_dir)
    rel = drive_dir.relative_to(PROJECT_DIR)
    return ensure_dir(LOCAL_WORK_DIR / rel)


def sync_dir_to_drive(local_dir: Path, drive_dir: Path, exclude_names=('latest_checkpoint.pt', 'latest_checkpoint.pkl')):
    local_dir, drive_dir = Path(local_dir), Path(drive_dir)
    if local_dir.resolve() == drive_dir.resolve():
        return
    ensure_dir(drive_dir)
    for item in local_dir.iterdir():
        if item.name in exclude_names:
            continue
        dst = drive_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            tmp = dst.with_suffix(dst.suffix + '.tmp')
            shutil.copy2(item, tmp)
            os.replace(tmp, dst)


def show_table(df, digits=1):
    """Display a table with its first column as row labels."""
    first = df.columns[0]
    with pd.option_context('display.float_format', f'{{:,.{digits}f}}'.format, 'display.max_columns', None, 'display.width', 200):
        display(df.set_index(first).rename_axis(index=None, columns=first))


# Cache exact Gymnasium initial positions for deterministic validation/test seed ranges.
_EVAL_STARTS_CACHE = {}

def get_gym_eval_starts(seed_base: int, n_episodes: int) -> np.ndarray:
    key = (int(seed_base), int(n_episodes))
    if key not in _EVAL_STARTS_CACHE:
        env = make_env()
        starts = np.empty(n_episodes, dtype=np.float64)
        try:
            for ep in range(n_episodes):
                obs, _ = env.reset(seed=int(seed_base) + ep)
                starts[ep] = float(obs[0])
        finally:
            env.close()
        _EVAL_STARTS_CACHE[key] = starts
    return _EVAL_STARTS_CACHE[key]


@njit(nogil=True)
def _mc_step_scalar_njit(pos, vel, action):
    vel = vel + (action - 1) * 0.001 - 0.0025 * math.cos(3.0 * pos)
    if vel < -0.07:
        vel = -0.07
    elif vel > 0.07:
        vel = 0.07
    pos = pos + vel
    if pos < -1.2:
        pos = -1.2
    elif pos > 0.6:
        pos = 0.6
    if pos == -1.2 and vel < 0.0:
        vel = 0.0
    terminated = (pos >= 0.5) and (vel >= 0.0)
    return pos, vel, terminated


@njit(nogil=True)
def _discretize_scalar_njit(pos, vel, n_bins):
    p_idx = int(math.floor((pos + 1.2) / 1.8 * n_bins))
    v_idx = int(math.floor((vel + 0.07) / 0.14 * n_bins))
    if p_idx < 0:
        p_idx = 0
    elif p_idx >= n_bins:
        p_idx = n_bins - 1
    if v_idx < 0:
        v_idx = 0
    elif v_idx >= n_bins:
        v_idx = n_bins - 1
    return p_idx, v_idx


@njit(nogil=True)
def _eval_q_table_njit(q_table, starts, n_bins, tie_u):
    n_episodes = len(starts)
    rewards = np.empty(n_episodes, dtype=np.float64)
    steps = np.empty(n_episodes, dtype=np.int64)
    successes = np.empty(n_episodes, dtype=np.float64)
    for ep in range(n_episodes):
        pos = starts[ep]
        vel = 0.0
        total = 0.0
        count = 0
        terminated = False
        while count < 200 and not terminated:
            p_idx, v_idx = _discretize_scalar_njit(pos, vel, n_bins)
            q0 = q_table[p_idx, v_idx, 0]
            q1 = q_table[p_idx, v_idx, 1]
            q2 = q_table[p_idx, v_idx, 2]
            m = q0
            if q1 > m:
                m = q1
            if q2 > m:
                m = q2
            tol = 1e-8 + 1e-5 * abs(m)
            t0 = abs(q0 - m) <= tol
            t1 = abs(q1 - m) <= tol
            t2 = abs(q2 - m) <= tol
            n_ties = (1 if t0 else 0) + (1 if t1 else 0) + (1 if t2 else 0)
            if n_ties == 1:
                action = 0 if t0 else (1 if t1 else 2)
            else:
                pick = int(tie_u[ep, count] * n_ties)
                if pick >= n_ties:
                    pick = n_ties - 1
                action = 0
                seen = 0
                if t0:
                    if seen == pick:
                        action = 0
                    seen += 1
                if t1:
                    if seen == pick:
                        action = 1
                    seen += 1
                if t2:
                    if seen == pick:
                        action = 2
            pos, vel, terminated = _mc_step_scalar_njit(pos, vel, action)
            total -= 1.0
            count += 1
        rewards[ep] = total
        steps[ep] = count
        successes[ep] = 1.0 if terminated else 0.0
    return rewards, steps, successes


def q_greedy_action(q_table, state, rng=None):
    values = q_table[state[0], state[1], :]
    best = np.flatnonzero(np.isclose(values, values.max()))
    if rng is None:
        return int(best[0])
    return int(rng.choice(best))


def evaluate_q_table(q_table, n_bins, n_episodes=1_000, seed_base=None, fast=False):
    if seed_base is None:
        seed_base = VALIDATION_SEED_BASE
    """Greedy evaluation of a Q-table on fixed starts, in Gymnasium or (fast=True) in compiled code."""
    if fast:
        starts = get_gym_eval_starts(seed_base, n_episodes)
        tie_rng = np.random.default_rng(seed_base + 991)
        tie_u = tie_rng.random((n_episodes, MC_MAX_STEPS))
        rewards, steps, successes = _eval_q_table_njit(q_table, starts, int(n_bins), tie_u)
        return {
            'mean_reward': float(np.mean(rewards)),
            'std_reward': float(np.std(rewards, ddof=1)) if len(rewards) > 1 else 0.0,
            'median_reward': float(np.median(rewards)),
            'min_reward': float(np.min(rewards)),
            'max_reward': float(np.max(rewards)),
            'success_rate': float(np.mean(successes)),
            'mean_steps': float(np.mean(steps)),
            'rewards': rewards.tolist(), 'steps': steps.tolist(), 'successes': successes.tolist()
        }

    env = make_env()
    rewards, steps, successes = [], [], []
    tie_rng = np.random.default_rng(seed_base + 991)
    try:
        for ep in range(n_episodes):
            obs, _ = env.reset(seed=seed_base + ep)
            total, count = 0.0, 0
            terminated = truncated = False
            while not (terminated or truncated):
                state = discretize_state(obs, n_bins)
                action = q_greedy_action(q_table, state, tie_rng)
                obs, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
                count += 1
            rewards.append(total)
            steps.append(count)
            successes.append(float(terminated))
    finally:
        env.close()
    return {
        'mean_reward': float(np.mean(rewards)),
        'std_reward': float(np.std(rewards, ddof=1)) if len(rewards) > 1 else 0.0,
        'median_reward': float(np.median(rewards)),
        'min_reward': float(np.min(rewards)),
        'max_reward': float(np.max(rewards)),
        'success_rate': float(np.mean(successes)),
        'mean_steps': float(np.mean(steps)),
        'rewards': rewards, 'steps': steps, 'successes': successes
    }


def evaluate_q_network(model, n_episodes=1_000, seed_base=None, batched=True):
    if seed_base is None:
        seed_base = TEST_SEED_BASE
    """Greedy evaluation of a Q-network: all episodes are played at the same time (always batched)."""
    was_training = model.training
    model.eval()
    try:
        starts = get_gym_eval_starts(seed_base, n_episodes)
        pos = starts.copy()
        vel = np.zeros(n_episodes, dtype=np.float64)
        steps = np.zeros(n_episodes, dtype=np.int64)
        terminated = np.zeros(n_episodes, dtype=bool)
        alive = np.ones(n_episodes, dtype=bool)

        with torch.inference_mode():
            for _ in range(MC_MAX_STEPS):
                idx = np.flatnonzero(alive)
                if len(idx) == 0:
                    break
                obs_batch = np.stack((pos[idx], vel[idx]), axis=1).astype(np.float32)
                x = torch.from_numpy(obs_batch).to(DEVICE, non_blocking=True)
                actions = model(x).argmax(dim=1).cpu().numpy()

                v_new = np.clip(vel[idx] + (actions - 1) * MC_FORCE - MC_GRAVITY * np.cos(3.0 * pos[idx]), -MC_VEL_MAX, MC_VEL_MAX)
                p_new = np.clip(pos[idx] + v_new, MC_POS_MIN, MC_POS_MAX)
                v_new = np.where((p_new == MC_POS_MIN) & (v_new < 0.0), 0.0, v_new)
                term_now = (p_new >= MC_GOAL_POS) & (v_new >= 0.0)

                pos[idx] = p_new
                vel[idx] = v_new
                steps[idx] += 1
                terminated[idx] = term_now
                alive[idx] = ~term_now

        rewards = -steps.astype(np.float64)
        successes = terminated.astype(np.float64)
        return {
            'mean_reward': float(np.mean(rewards)),
            'std_reward': float(np.std(rewards, ddof=1)) if len(rewards) > 1 else 0.0,
            'median_reward': float(np.median(rewards)),
            'min_reward': float(np.min(rewards)),
            'max_reward': float(np.max(rewards)),
            'success_rate': float(np.mean(successes)),
            'mean_steps': float(np.mean(steps)),
            'rewards': rewards.tolist(), 'steps': steps.tolist(), 'successes': successes.tolist()
        }
    finally:
        model.train(was_training)


# ==================== TABULAR NUMBA TRAINING ENGINE ====================
# Compiled training loop for the three tabular methods, and the function that runs one training
@njit(nogil=True)
def _eps_greedy_scalar_njit(q_table, p_idx, v_idx, epsilon):
    if np.random.random() < epsilon:
        return int(np.random.randint(0, 3))
    q0 = q_table[p_idx, v_idx, 0]
    q1 = q_table[p_idx, v_idx, 1]
    q2 = q_table[p_idx, v_idx, 2]
    m = q0
    if q1 > m:
        m = q1
    if q2 > m:
        m = q2
    tol = 1e-8 + 1e-5 * abs(m)
    t0 = abs(q0 - m) <= tol
    t1 = abs(q1 - m) <= tol
    t2 = abs(q2 - m) <= tol
    n_ties = (1 if t0 else 0) + (1 if t1 else 0) + (1 if t2 else 0)
    if n_ties == 1:
        return 0 if t0 else (1 if t1 else 2)
    pick = int(np.random.randint(0, n_ties))
    seen = 0
    if t0:
        if seen == pick:
            return 0
        seen += 1
    if t1:
        if seen == pick:
            return 1
        seen += 1
    return 2


@njit(nogil=True)
def _expected_q_scalar_njit(q_table, p_idx, v_idx, epsilon):
    q0 = q_table[p_idx, v_idx, 0]
    q1 = q_table[p_idx, v_idx, 1]
    q2 = q_table[p_idx, v_idx, 2]
    m = q0
    if q1 > m:
        m = q1
    if q2 > m:
        m = q2
    tol = 1e-8 + 1e-5 * abs(m)
    t0 = 1.0 if abs(q0 - m) <= tol else 0.0
    t1 = 1.0 if abs(q1 - m) <= tol else 0.0
    t2 = 1.0 if abs(q2 - m) <= tol else 0.0
    n_ties = t0 + t1 + t2
    base_p = epsilon / 3.0
    bonus = (1.0 - epsilon) / n_ties
    return (base_p + bonus * t0) * q0 + (base_p + bonus * t1) * q1 + (base_p + bonus * t2) * q2


@njit(nogil=True)
def _run_tabular_chunk_njit(
    method_id, q_table, starts, n_bins,
    alpha_initial, alpha_min, decay_horizon, gamma,
    eps_start, eps_min, eps_decay_eps, ep_start_num,
    rng_seed, bootstrap_on_truncation
):
    """Compiled multi-episode chunk runner (method_id: 0=Q-Learning, 1=SARSA, 2=Expected SARSA)."""
    np.random.seed(rng_seed)
    n_eps = len(starts)
    rewards = np.empty(n_eps, dtype=np.float64)
    steps_arr = np.empty(n_eps, dtype=np.int64)
    eps_arr = np.empty(n_eps, dtype=np.float64)
    alpha_arr = np.empty(n_eps, dtype=np.float64)
    dh = decay_horizon if decay_horizon > 1.0 else 1.0
    eh = eps_decay_eps if eps_decay_eps > 1 else 1

    for i in range(n_eps):
        ep = ep_start_num + i
        alpha = alpha_initial * math.exp(-ep / dh)
        if alpha < alpha_min:
            alpha = alpha_min
        frac = ep / eh
        if frac > 1.0:
            frac = 1.0
        epsilon = eps_start + frac * (eps_min - eps_start)

        pos = starts[i]
        vel = 0.0
        p_idx, v_idx = _discretize_scalar_njit(pos, vel, n_bins)
        action = _eps_greedy_scalar_njit(q_table, p_idx, v_idx, epsilon)

        total_reward = 0.0
        step_count = 0
        terminated = False

        while step_count < 200 and not terminated:
            pos, vel, terminated = _mc_step_scalar_njit(pos, vel, action)
            step_count += 1
            truncated = (step_count >= 200) and (not terminated)
            done = terminated or truncated
            stop_bootstrap = terminated if bootstrap_on_truncation else done
            np_idx, nv_idx = _discretize_scalar_njit(pos, vel, n_bins)
            old_q = q_table[p_idx, v_idx, action]

            if method_id == 0:  # Q-Learning
                if stop_bootstrap:
                    next_val = 0.0
                else:
                    nq0 = q_table[np_idx, nv_idx, 0]
                    nq1 = q_table[np_idx, nv_idx, 1]
                    nq2 = q_table[np_idx, nv_idx, 2]
                    next_val = nq0 if nq0 >= nq1 else nq1
                    if nq2 > next_val:
                        next_val = nq2
                q_table[p_idx, v_idx, action] = old_q + alpha * (-1.0 + gamma * next_val - old_q)
                if not done:
                    action = _eps_greedy_scalar_njit(q_table, np_idx, nv_idx, epsilon)
            elif method_id == 1:  # SARSA
                cur_a = action
                if stop_bootstrap:
                    target = -1.0
                    if not done:
                        action = _eps_greedy_scalar_njit(q_table, np_idx, nv_idx, epsilon)
                else:
                    next_action = _eps_greedy_scalar_njit(q_table, np_idx, nv_idx, epsilon)
                    target = -1.0 + gamma * q_table[np_idx, nv_idx, next_action]
                    action = next_action
                q_table[p_idx, v_idx, cur_a] = old_q + alpha * (target - old_q)
            else:  # Expected SARSA
                cur_a = action
                if stop_bootstrap:
                    next_val = 0.0
                else:
                    next_val = _expected_q_scalar_njit(q_table, np_idx, nv_idx, epsilon)
                q_table[p_idx, v_idx, cur_a] = old_q + alpha * (-1.0 + gamma * next_val - old_q)
                if not done:
                    action = _eps_greedy_scalar_njit(q_table, np_idx, nv_idx, epsilon)

            total_reward -= 1.0
            p_idx, v_idx = np_idx, nv_idx

        rewards[i] = total_reward
        steps_arr[i] = step_count
        eps_arr[i] = epsilon
        alpha_arr[i] = alpha

    return rewards, steps_arr, eps_arr, alpha_arr


def _tabular_method_id(method: str) -> int:
    if method.startswith('Q-Learning'):
        return 0
    if method == 'SARSA':
        return 1
    if method == 'Expected SARSA':
        return 2
    raise ValueError(f'Unknown tabular method: {method}')


def train_tabular_run(method, seed, n_bins, episodes, params, run_dir,
                      eval_every=10_000, eval_episodes=100, final_episodes=1_000,
                      final_seed_base=None, resume=True, force_retrain=None,
                      verbose=True):
    """Train one tabular agent, or return its saved result if it exists."""
    if final_seed_base is None:
        final_seed_base = TEST_SEED_BASE
    if force_retrain is None:
        force_retrain = FORCE_RETRAIN
    drive_run_dir = ensure_dir(run_dir)
    local_run_dir = work_dir_for(drive_run_dir)
    drive_metrics_path = drive_run_dir / 'final_metrics.json'
    metrics_path = local_run_dir / 'final_metrics.json'
    best_path = local_run_dir / 'best_q_table.npz'
    checkpoint_path = local_run_dir / 'latest_checkpoint.pkl'
    train_csv = local_run_dir / 'training_trace.csv'
    eval_csv = local_run_dir / 'evaluation_trace.csv'

    require_saved_result(drive_metrics_path)
    if drive_metrics_path.exists() and (RUN_MODE == "load" or not force_retrain):
        return read_json(drive_metrics_path)
    if force_retrain:
        for base in (local_run_dir, drive_run_dir):
            for old_file in [base / 'final_metrics.json', base / 'best_q_table.npz',
                             base / 'latest_checkpoint.pkl', base / 'training_trace.csv',
                             base / 'evaluation_trace.csv']:
                if old_file.exists():
                    old_file.unlink()

    method_id = _tabular_method_id(method)
    q_table = np.zeros((n_bins, n_bins, N_ACTIONS), dtype=np.float64)
    start_episode = 0
    best_reward = -np.inf
    eval_rows = []
    start_rng = np.random.default_rng(int(seed) + 123_456)

    if resume and checkpoint_path.exists() and not force_retrain:
        with open(checkpoint_path, 'rb') as f:
            saved = pickle.load(f)
        q_table = saved['q_table']
        start_episode = int(saved['episode'])
        best_reward = float(saved['best_reward'])
        eval_rows = saved['eval_rows']
        if 'start_rng_state' in saved:
            start_rng.bit_generator.state = saved['start_rng_state']
        if verbose:
            print(f'Resuming {method}, seed={seed}, episode={start_episode:,}.')

    alpha_initial = float(params['alpha_initial'])
    alpha_min = float(params.get('alpha_min', 0.0001))
    decay_horizon = float(params['decay_horizon'])
    gamma = float(params['gamma'])
    eps_start = float(params.get('epsilon_start', params.get('epsilon', 0.1)))
    eps_min = float(params.get('epsilon_min', params.get('epsilon', eps_start)))
    eps_decay_eps = int(params.get('epsilon_decay_episodes', 50_000))

    # Pre-warm eval start states before threaded execution
    get_gym_eval_starts(VALIDATION_SEED_BASE, eval_episodes)

    started = time.time()
    ep_cur = start_episode
    while ep_cur < episodes:
        chunk_end = min(episodes, ((ep_cur // eval_every) + 1) * eval_every)
        chunk_len = chunk_end - ep_cur
        starts = start_rng.uniform(-0.6, -0.4, size=chunk_len)
        chunk_seed = (int(seed) * 1_000_003 + ep_cur + 50_000) % (2**31 - 1)

        rewards, steps_arr, eps_arr, alpha_arr = _run_tabular_chunk_njit(
            method_id, q_table, starts, int(n_bins),
            alpha_initial, alpha_min, decay_horizon, gamma,
            eps_start, eps_min, eps_decay_eps, ep_cur + 1,
            chunk_seed, bool(BOOTSTRAP_TABULAR_ON_TRUNCATION)
        )

        # Persist episode trace in one vectorized chunk write
        ep_nums = np.arange(ep_cur + 1, chunk_end + 1, dtype=np.int64)
        pd.DataFrame({
            'episode': ep_nums, 'reward': rewards, 'steps': steps_arr,
            'epsilon': eps_arr, 'alpha': alpha_arr
        }).to_csv(train_csv, mode='a', header=not train_csv.exists(), index=False)

        ep_cur = chunk_end
        ev = evaluate_q_table(q_table, n_bins, eval_episodes, VALIDATION_SEED_BASE, fast=True)
        row = {
            'episode': ep_cur, 'mean_reward': ev['mean_reward'],
            'std_reward': ev['std_reward'], 'success_rate': ev['success_rate'],
            'mean_steps': ev['mean_steps']
        }
        eval_rows.append(row)
        if verbose:
            print(f'{method} seed {seed} | episode {ep_cur:,}/{episodes:,} | '
                  f'reward={row["mean_reward"]:.2f} ± {row["std_reward"]:.2f} | '
                  f'success={row["success_rate"]:.1%} ({time.time() - started:.1f}s)')

        if row['mean_reward'] > best_reward:
            best_reward = row['mean_reward']
            np.savez_compressed(
                best_path, q_table=q_table, best_episode=ep_cur,
                best_validation_reward=best_reward, n_bins=n_bins
            )

        pd.DataFrame(eval_rows).to_csv(eval_csv, index=False)
        with open(checkpoint_path, 'wb') as f:
            pickle.dump({
                'q_table': q_table, 'episode': ep_cur,
                'best_reward': best_reward, 'eval_rows': eval_rows,
                'start_rng_state': start_rng.bit_generator.state
            }, f)

    saved = np.load(best_path)
    best_q = saved['q_table']
    best_episode = int(saved['best_episode'])
    saved.close()

    # Final evaluation in real Gymnasium 
    final_eval = evaluate_q_table(best_q, n_bins, final_episodes, final_seed_base, fast=False)
    pd.DataFrame({
        'episode': np.arange(1, final_episodes + 1),
        'reward': final_eval['rewards'], 'steps': final_eval['steps'],
        'success': final_eval['successes']
    }).to_csv(local_run_dir / f'final_evaluation_{final_episodes}.csv', index=False)

    final_best_q_path = drive_run_dir / 'best_q_table.npz'
    result = {
        'algorithm': method, 'train_seed': int(seed), 'episodes_trained': int(episodes),
        'n_bins': int(n_bins), 'q_table_shape': list(best_q.shape),
        'best_checkpoint_episode': best_episode,
        'best_validation_reward': float(best_reward),
        'final_mean_reward': final_eval['mean_reward'],
        'final_std_reward': final_eval['std_reward'],
        'success_rate': final_eval['success_rate'],
        'mean_steps': final_eval['mean_steps'],
        'final_evaluation_episodes': int(final_episodes),
        'validation_seed_base': int(VALIDATION_SEED_BASE),
        'test_seed_base': int(final_seed_base),
        'training_seconds_this_run': float(time.time() - started),
        'best_q_table_path': str(final_best_q_path)
    }
    save_json(metrics_path, result)
    save_json(local_run_dir / 'config.json', {'method': method, 'seed': seed, 'n_bins': n_bins, 'episodes': episodes, 'params': params})

    if CLEANUP_HEAVY_CHECKPOINTS_AFTER_COMPLETION and checkpoint_path.exists():
        checkpoint_path.unlink()
    sync_dir_to_drive(local_run_dir, drive_run_dir)
    return result


def warm_tabular_jit():
    """Compile tabular Numba kernels once before parallel execution."""
    _warm_q = np.zeros((12, 12, 3), dtype=np.float64)
    for _method in range(3):
        _run_tabular_chunk_njit(
            _method, _warm_q, np.array([-0.5, -0.5]), 12,
            0.01, 0.0001, 1000.0, 0.99, 0.1, 0.01, 100, 1, 42, False
        )
    _eval_q_table_njit(_warm_q, np.array([-0.5]), 12, np.zeros((1, 200)))


# ==================== BO2 VECTORIZED PHYSICS & PARALLEL NUMBA ENGINE ====================
# Physics for many cars at once, the two grids, and the check against Gymnasium
def bo2_physics_step(pos, vel, action):
    vel = np.clip(vel + (action - 1) * MC_FORCE - MC_GRAVITY * np.cos(3 * pos), -MC_VEL_MAX, MC_VEL_MAX)
    pos = np.clip(pos + vel, MC_POS_MIN, MC_POS_MAX)
    vel = np.where((pos == MC_POS_MIN) & (vel < 0), 0.0, vel)
    return pos, vel, (pos >= MC_GOAL_POS) & (vel >= 0)

BO2_GRIDS = {
    "19×15": dict(n_pos=19, n_vel=15,   # rounding example of the paper
                  index=lambda p, v: (np.rint(p * 10) + 12) * 15 + (np.rint(v * 100) + 7)),
    "12×12": dict(n_pos=12, n_vel=12,   # equal cells
                  index=lambda p, v: np.minimum(np.floor((p + 1.2) / 1.8 * 12), 11) * 12
                                     + np.minimum(np.floor((v + 0.07) / 0.14 * 12), 11)),
}

# Training of many agents in parallel, and evaluation of their final greedy policies
@njit(parallel=True, nogil=True)
def _bo2_train_batch_njit(alphas, decays, epsilons, gammas, starts, n_episodes, grid_id, n_states, tie_isclose, rng_seed):
    B = len(alphas)
    Q = np.zeros((B, n_states, 3), dtype=np.float64)
    rewards = np.empty((B, n_episodes), dtype=np.float64)

    for b in prange(B):
        np.random.seed((rng_seed + b * 104_729) % (2**31 - 1))
        alpha_floor = alphas[b]
        decay_val = decays[b]
        eps_floor = epsilons[b]
        gamma_val = gammas[b]

        for ep in range(n_episodes):
            raw_decay = 1.0 - math.log10((ep + 1.0) / decay_val)
            if raw_decay > 1.0:
                raw_decay = 1.0
            lr = raw_decay if raw_decay > alpha_floor else alpha_floor
            eps = raw_decay if raw_decay > eps_floor else eps_floor

            pos = starts[b, ep]
            vel = 0.0
            ret = 0.0
            step = 0
            done_goal = False

            if grid_id == 0:
                pi = int(round(pos * 10.0)) + 12
                vi = int(round(vel * 100.0)) + 7
                if pi < 0: pi = 0
                elif pi > 18: pi = 18
                if vi < 0: vi = 0
                elif vi > 14: vi = 14
                s = pi * 15 + vi
            else:
                pi = int(math.floor((pos + 1.2) / 1.8 * 12.0))
                vi = int(math.floor((vel + 0.07) / 0.14 * 12.0))
                if pi > 11: pi = 11
                if pi < 0: pi = 0
                if vi > 11: vi = 11
                if vi < 0: vi = 0
                s = pi * 12 + vi

            while step < 200 and not done_goal:
                q0 = Q[b, s, 0]; q1 = Q[b, s, 1]; q2 = Q[b, s, 2]
                if np.random.random() < eps:
                    a = int(np.random.randint(0, 3))
                else:
                    m = q0
                    if q1 > m: m = q1
                    if q2 > m: m = q2
                    if tie_isclose:
                        tol = 1e-8 + 1e-5 * abs(m)
                        t0 = abs(q0 - m) <= tol
                        t1 = abs(q1 - m) <= tol
                        t2 = abs(q2 - m) <= tol
                    else:
                        t0 = q0 >= m - 1e-12
                        t1 = q1 >= m - 1e-12
                        t2 = q2 >= m - 1e-12
                    n_ties = (1 if t0 else 0) + (1 if t1 else 0) + (1 if t2 else 0)
                    if n_ties == 1:
                        a = 0 if t0 else (1 if t1 else 2)
                    else:
                        pick = int(np.random.randint(0, n_ties))
                        seen = 0
                        a = 2
                        if t0:
                            if seen == pick: a = 0
                            seen += 1
                        if t1:
                            if seen == pick: a = 1
                            seen += 1

                vel = vel + (a - 1) * 0.001 - 0.0025 * math.cos(3.0 * pos)
                if vel < -0.07: vel = -0.07
                elif vel > 0.07: vel = 0.07
                pos = pos + vel
                if pos < -1.2: pos = -1.2
                elif pos > 0.6: pos = 0.6
                if pos == -1.2 and vel < 0.0:
                    vel = 0.0
                done_goal = (pos >= 0.5) and (vel >= 0.0)
                step += 1

                if grid_id == 0:
                    pi = int(round(pos * 10.0)) + 12
                    vi = int(round(vel * 100.0)) + 7
                    if pi < 0: pi = 0
                    elif pi > 18: pi = 18
                    if vi < 0: vi = 0
                    elif vi > 14: vi = 14
                    ns = pi * 15 + vi
                else:
                    pi = int(math.floor((pos + 1.2) / 1.8 * 12.0))
                    vi = int(math.floor((vel + 0.07) / 0.14 * 12.0))
                    if pi > 11: pi = 11
                    if pi < 0: pi = 0
                    if vi > 11: vi = 11
                    if vi < 0: vi = 0
                    ns = pi * 12 + vi

                if done_goal:
                    target = -1.0
                else:
                    nq0 = Q[b, ns, 0]; nq1 = Q[b, ns, 1]; nq2 = Q[b, ns, 2]
                    nm = nq0 if nq0 >= nq1 else nq1
                    if nq2 > nm: nm = nq2
                    target = -1.0 + gamma_val * nm

                Q[b, s, a] += lr * (target - Q[b, s, a])
                ret -= 1.0
                s = ns

            rewards[b, ep] = ret

    return Q, rewards

def bo2_train_batch(configs, seeds, n_episodes, grid, rng_seed=2022, tie="exact"):
    g = BO2_GRIDS[grid]; n_states = g["n_pos"] * g["n_vel"]
    alpha, decay, epsilon, gamma = (np.array([c[k] for c in configs], np.float64) for k in ("alpha", "decay", "epsilon", "gamma"))
    B = len(configs)
    starts = np.stack([np.random.default_rng(s).uniform(-0.6, -0.4, n_episodes) for s in seeds])
    grid_id = 0 if grid == "19×15" else 1
    Q_flat, rewards = _bo2_train_batch_njit(
        alpha, decay, epsilon, gamma, starts, int(n_episodes),
        grid_id, int(n_states), tie == "isclose", int(rng_seed)
    )
    return Q_flat.reshape(B, g["n_pos"], g["n_vel"], 3), rewards

def bo2_evaluate(Q, grid, tie="first"):
    g = BO2_GRIDS[grid]; B = len(Q); flat = Q.reshape(B, -1, 3); trng = np.random.default_rng(7)
    ag = np.repeat(np.arange(B), BO2_N_EVAL); pos = np.tile(BO2_EVAL_STARTS, B); vel = np.zeros_like(pos)
    steps = np.zeros(len(pos), int); alive = np.ones(len(pos), bool)
    for _ in range(MC_MAX_STEPS):
        q = flat[ag, g["index"](pos, vel).astype(int)]
        if tie == "isclose":
            a = np.argmax(np.isclose(q, q.max(1, keepdims=True), rtol=1e-5, atol=1e-8) * trng.random(q.shape), axis=1)
        else:
            a = np.argmax(q, axis=1)
        p2, v2, goal = bo2_physics_step(pos, vel, a)
        pos, vel = np.where(alive, p2, pos), np.where(alive, v2, vel); steps += alive; alive &= ~goal
    return -steps.reshape(B, BO2_N_EVAL)

def bo2_run_settings(names, seeds, n_episodes, grid, tie="exact", block=50_000):
    """Train every setting with every seed. Returns the scores, the first Q-table and the training curves."""
    t0 = time.perf_counter()
    seeds = list(seeds)
    rows, q_first, curves = [], {}, {}
    for nm in names:
        Q, R = bo2_train_batch([BO2_PAPER[nm]] * len(seeds), seeds, n_episodes, grid, tie=tie)
        G = bo2_evaluate(Q, grid, "isclose" if tie == "isclose" else "first")
        w = R.reshape(len(seeds), -1, block).mean(2)
        q_first[nm] = (seeds[0], Q[0].copy(), float(G[0].mean()))
        curves[nm] = w
        for idx_s, s in enumerate(seeds):
            rows.append({
                "config": nm, "grid": grid, "tie": tie, "seed": s,
                "last50k": float(w[idx_s, -1]),
                "greedy": float(G[idx_s].mean()),
                "success": float((G[idx_s] > -200).mean()),
                "last100": float(R[idx_s, -100:].mean()),
            })
    print(f"{len(rows)} trainings ({len(names)} settings × {len(seeds)} seeds) of {n_episodes:,} episodes "
          f"on the {grid} grid in {time.perf_counter() - t0:.0f} s")
    return pd.DataFrame(rows), q_first, curves


# ==================== BO3 TABULAR OPTUNA ENGINE ====================
# One Optuna study: search space, objective and pruning
def run_tabular_optuna_study(method_label, method_id, study_name, study_folder,
                             n_trials, seed_base, episodes_budget=None,
                             eval_every=None, eval_eps=None,
                             seeds_per_trial=None):
    """Run one study, or load its saved trials. Returns the trials and the best settings."""
    if episodes_budget is None:
        episodes_budget = QL_TRIAL_EPISODES
    if eval_every is None:
        eval_every = QL_TRIAL_EVAL_EVERY
    if eval_eps is None:
        eval_eps = QL_TRIAL_EVAL_EPISODES
    if seeds_per_trial is None:
        seeds_per_trial = TABULAR_OPTUNA_SEEDS_PER_TRIAL
    drive_dir = ensure_dir(EXPERIMENTS_DIR / study_folder)
    slug = method_label.lower().replace(' ', '_').replace('-', '')
    trials_path, best_path = TABLES_DIR / f'bo3_{slug}_optuna_trials.csv', drive_dir / 'best_params.json'
    if RUN_MODE == "load":
        require_saved_result(trials_path)
        require_saved_result(best_path)
        return pd.read_csv(trials_path), read_json(best_path)

    get_gym_eval_starts(900_000, 200)
    local_dir = ensure_dir(WORK_EXPERIMENTS_DIR / study_folder)
    drive_db = drive_dir / 'study.sqlite3'
    local_db = local_dir / 'study.sqlite3'
    if drive_db.exists() and not local_db.exists():
        shutil.copy2(drive_db, local_db)

    study = optuna.create_study(
        study_name=study_name,
        storage=f'sqlite:///{local_db.as_posix()}',
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=seed_base, multivariate=True),
        pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=2),
        load_if_exists=True
    )
    for old_trial in study.trials:
        if old_trial.state == optuna.trial.TrialState.RUNNING:
            study.tell(old_trial.number, state=optuna.trial.TrialState.FAIL)

    def objective(trial):
        n_bins = int(trial.suggest_categorical('n_bins', [8, 10, 12, 14, 16, 20]))
        eps_start = float(trial.suggest_float('epsilon_start', 0.01, 0.50, log=True))
        eps_min = float(trial.suggest_float('epsilon_min', 0.0002, 0.02, log=True))
        if eps_min > eps_start:
            eps_min = eps_start
        params = {
            'n_bins': n_bins,
            'alpha_initial': float(trial.suggest_float('alpha_initial', 0.002, 0.08, log=True)),
            'alpha_min': float(trial.suggest_float('alpha_min', 1e-5, 1e-3, log=True)),
            'decay_horizon': float(trial.suggest_float('decay_horizon', 15_000.0, 400_000.0, log=True)),
            'gamma': float(trial.suggest_float('gamma', 0.970, 0.999)),
            'epsilon_start': eps_start,
            'epsilon_min': eps_min,
            'epsilon_decay_episodes': int(trial.suggest_int('epsilon_decay_episodes', 10_000, 150_000, log=True)),
        }

        trial_seeds = [seed_base + trial.number * 10 + s for s in range(seeds_per_trial)]
        q_tables = [np.zeros((n_bins, n_bins, N_ACTIONS), dtype=np.float64) for _ in trial_seeds]
        start_rngs = [np.random.default_rng(s + 123_456) for s in trial_seeds]
        seed_traces = [[] for _ in trial_seeds]

        ep_cur = 0
        with ThreadPoolExecutor(max_workers=min(len(trial_seeds), N_CPU_WORKERS)) as ex:
            while ep_cur < episodes_budget:
                chunk_end = min(episodes_budget, ep_cur + eval_every)
                chunk_len = chunk_end - ep_cur

                def _step_seed(idx):
                    starts = start_rngs[idx].uniform(-0.6, -0.4, size=chunk_len)
                    chunk_seed = (trial_seeds[idx] * 1_000_003 + ep_cur + 50_000) % (2**31 - 1)
                    _run_tabular_chunk_njit(
                        method_id, q_tables[idx], starts, n_bins,
                        params['alpha_initial'], params['alpha_min'],
                        params['decay_horizon'], params['gamma'],
                        params['epsilon_start'], params['epsilon_min'],
                        params['epsilon_decay_episodes'],
                        ep_cur + 1, chunk_seed, bool(BOOTSTRAP_TABULAR_ON_TRUNCATION)
                    )
                    ev = evaluate_q_table(q_tables[idx], n_bins, eval_eps, 900_000, fast=True)
                    return ev['mean_reward']

                step_scores = list(ex.map(_step_seed, range(len(trial_seeds))))
                for idx, sc in enumerate(step_scores):
                    seed_traces[idx].append(sc)
                ep_cur = chunk_end

                # Report running stability-aware score across all seeds in this trial
                mean_best = float(np.mean([max(tr) for tr in seed_traces]))
                mean_cur = float(np.mean(step_scores))
                trial.report(0.5 * mean_best + 0.5 * mean_cur, step=ep_cur)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        # Final objective blends peak achievable policy + end-of-training stability across seeds
        seed_objs = [
            0.5 * float(np.max(tr)) + 0.5 * float(np.mean(tr[-2:]))
            for tr in seed_traces
        ]
        return float(np.mean(seed_objs))

    resolved = sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for t in study.trials)
    n_remaining = max(0, int(n_trials) - resolved)
    print(f'[{method_label} Optuna] Existing trials: {len(study.trials)} | remaining: {n_remaining} | seeds/trial: {seeds_per_trial}')
    t0 = time.time()
    if n_remaining > 0:
        study.optimize(objective, n_trials=n_remaining, gc_after_trial=True)
    print(f'[{method_label} Optuna] Finished in {time.time() - t0:.1f}s')

    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not complete:
        raise RuntimeError(f'No completed {method_label} Optuna trial.')
    best_trial = max(complete, key=lambda t: t.value)
    best_params = dict(best_trial.params)
    if best_params['epsilon_min'] > best_params['epsilon_start']:
        best_params['epsilon_min'] = best_params['epsilon_start']
    save_json(best_path, {
        'method': method_label, 'best_trial': best_trial.number,
        'objective': best_trial.value, 'params': best_params
    })
    if local_db.resolve() != drive_db.resolve() and local_db.exists():
        tmp = drive_db.with_suffix('.sqlite3.tmp')
        shutil.copy2(local_db, tmp)
        os.replace(tmp, drive_db)
    study.trials_dataframe().to_csv(trials_path, index=False)
    return pd.read_csv(trials_path), read_json(best_path)


# ==================== BO4 DEEP-Q NETWORKS, SUMTREE PER & REPLAY BUFFERS ====================
# Q-networks, a fast NumPy copy for driving, and the two replay memories (uniform and prioritized)
from collections import deque

HIDDEN_SIZES = (256, 256)
MAX_GRAD_NORM = 10.0
LEARNING_STARTS = 1_000


class QNetwork(nn.Module):
    def __init__(self, input_dim=2, hidden_sizes=HIDDEN_SIZES, output_dim=3):
        super().__init__()
        layers = []
        d = input_dim
        for h in hidden_sizes:
            layers.extend([nn.Linear(d, h), nn.ReLU()])
            d = h
        layers.append(nn.Linear(d, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DuelingQNetwork(nn.Module):
    """Dueling architecture: Q(s, a) = V(s) + (A(s, a) - mean_a A(s, a))."""
    def __init__(self, input_dim=2, hidden_sizes=HIDDEN_SIZES, output_dim=3):
        super().__init__()
        h1 = hidden_sizes[0]
        h_stream = max(64, hidden_sizes[-1] // 2)
        self.feature = nn.Sequential(nn.Linear(input_dim, h1), nn.ReLU())
        self.value_stream = nn.Sequential(nn.Linear(h1, h_stream), nn.ReLU(), nn.Linear(h_stream, 1))
        self.adv_stream = nn.Sequential(nn.Linear(h1, h_stream), nn.ReLU(), nn.Linear(h_stream, output_dim))

    def forward(self, x):
        feat = self.feature(x)
        val = self.value_stream(feat)
        adv = self.adv_stream(feat)
        return val + (adv - adv.mean(dim=1, keepdim=True))


def build_q_network(architecture='standard'):
    if architecture == 'dueling':
        return DuelingQNetwork()
    return QNetwork()


class FastQInference:
    """NumPy copy of a Q-network: choosing one action at a time is faster on the CPU."""
    def __init__(self, model: nn.Module):
        self.is_dueling = isinstance(model, DuelingQNetwork)
        self.weights = []
        self.biases = []
        self.sync_from(model)

    def sync_from(self, model: nn.Module):
        w_list, b_list = [], []
        if self.is_dueling:
            # Argmax over Q(s,a) = V(s) + A(s,a) - mean(A) depends strictly on feature + adv_stream
            seq = list(model.feature) + list(model.adv_stream)
        else:
            seq = list(model.net)
        for layer in seq:
            if isinstance(layer, nn.Linear):
                w_list.append(layer.weight.detach().cpu().numpy().T.copy())
                b_list.append(layer.bias.detach().cpu().numpy().copy())
        self.weights = w_list
        self.biases = b_list

    def greedy_action(self, pos: float, vel: float) -> int:
        x = np.array([pos, vel], dtype=np.float32)
        n_layers = len(self.weights)
        for i in range(n_layers - 1):
            x = np.maximum(0.0, x @ self.weights[i] + self.biases[i])
        out = x @ self.weights[-1] + self.biases[-1]
        return int(np.argmax(out))


@njit(nogil=True)
def _sumtree_update_njit(tree, tree_cap, data_idx, p_alpha):
    node = data_idx + tree_cap
    delta = p_alpha - tree[node]
    tree[node] = p_alpha
    node >>= 1
    while node >= 1:
        tree[node] += delta
        node >>= 1


@njit(nogil=True)
def _sumtree_batch_update_njit(tree, tree_cap, indices, p_alphas):
    for k in range(len(indices)):
        node = int(indices[k]) + tree_cap
        val = p_alphas[k]
        delta = val - tree[node]
        tree[node] = val
        node >>= 1
        while node >= 1:
            tree[node] += delta
            node >>= 1


@njit(nogil=True)
def _sumtree_sample_njit(tree, tree_cap, size, batch_size, u_vals):
    total = tree[1]
    indices = np.empty(batch_size, dtype=np.int64)
    priorities = np.empty(batch_size, dtype=np.float64)
    if total <= 0.0:
        for k in range(batch_size):
            idx = int(u_vals[k] * size)
            if idx >= size:
                idx = size - 1
            indices[k] = idx
            priorities[k] = 1.0
        return indices, priorities, float(size)

    seg = total / batch_size
    for k in range(batch_size):
        target = (k + u_vals[k]) * seg
        if target >= total:
            target = total - 1e-12
        node = 1
        while node < tree_cap:
            left = node << 1
            left_val = tree[left]
            if target <= left_val:
                node = left
            else:
                target -= left_val
                node = left + 1
        data_idx = node - tree_cap
        if data_idx >= size:
            data_idx = size - 1
        indices[k] = data_idx
        priorities[k] = tree[data_idx + tree_cap]
    return indices, priorities, total


class UniformReplayBuffer:
    """Replay buffer supporting both 1-step and N-step transitions via per-transition gamma_n."""
    def __init__(self, capacity, obs_dim=2):
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.actions = np.zeros(capacity, np.int64)
        self.rewards = np.zeros(capacity, np.float32)
        self.terminated = np.zeros(capacity, np.float32)
        self.gammas_n = np.ones(capacity, np.float32)
        self.position = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, terminated, gamma_n=None):
        i = self.position
        self.obs[i] = obs; self.next_obs[i] = next_obs
        self.actions[i] = action; self.rewards[i] = reward
        self.terminated[i] = float(terminated)
        self.gammas_n[i] = float(gamma_n) if gamma_n is not None else -1.0
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device, beta=1.0):
        idx = np.random.randint(0, self.size, size=batch_size)
        states = torch.from_numpy(self.obs[idx]).to(device, non_blocking=True)
        actions = torch.from_numpy(self.actions[idx]).to(device, non_blocking=True).unsqueeze(1)
        rewards = torch.from_numpy(self.rewards[idx]).to(device, non_blocking=True).unsqueeze(1)
        next_states = torch.from_numpy(self.next_obs[idx]).to(device, non_blocking=True)
        terminated = torch.from_numpy(self.terminated[idx]).to(device, non_blocking=True).unsqueeze(1)
        gammas_n = torch.from_numpy(self.gammas_n[idx]).to(device, non_blocking=True).unsqueeze(1)
        weights = torch.ones((batch_size, 1), dtype=torch.float32, device=device)
        return states, actions, rewards, next_states, terminated, gammas_n, weights, idx

    def state_dict(self):
        return {k: getattr(self, k).copy() for k in ['obs','next_obs','actions','rewards','terminated','gammas_n']} | {'position':self.position,'size':self.size}

    def load_state_dict(self, d):
        for k in ['obs','next_obs','actions','rewards','terminated']:
            getattr(self, k)[:] = d[k]
        if 'gammas_n' in d:
            self.gammas_n[:] = d['gammas_n']
        self.position = int(d['position']); self.size = int(d['size'])


class PrioritizedReplayBuffer(UniformReplayBuffer):
    """O(log N) SumTree Prioritized Replay Buffer supporting 1-step & N-step transitions."""
    def __init__(self, capacity, obs_dim=2, alpha=0.6, priority_eps=1e-6):
        super().__init__(capacity, obs_dim)
        self.alpha = float(alpha)
        self.priority_eps = float(priority_eps)
        tree_cap = 1
        while tree_cap < self.capacity:
            tree_cap <<= 1
        self.tree_cap = tree_cap
        self.tree = np.zeros(2 * tree_cap, dtype=np.float64)
        self.max_priority = 1.0

    def add(self, obs, action, reward, next_obs, terminated, gamma_n=None):
        i = self.position
        super().add(obs, action, reward, next_obs, terminated, gamma_n=gamma_n)
        p_alpha = float(self.max_priority ** self.alpha)
        _sumtree_update_njit(self.tree, self.tree_cap, i, p_alpha)

    def sample(self, batch_size, device, beta=0.4):
        u_vals = np.random.random(batch_size)
        idx, p_alphas, total_p = _sumtree_sample_njit(self.tree, self.tree_cap, self.size, batch_size, u_vals)
        probs = np.maximum(p_alphas / max(total_p, 1e-12), 1e-12)
        weights = (self.size * probs) ** (-beta)
        weights /= max(float(weights.max()), 1e-12)

        states = torch.from_numpy(self.obs[idx]).to(device, non_blocking=True)
        actions = torch.from_numpy(self.actions[idx]).to(device, non_blocking=True).unsqueeze(1)
        rewards = torch.from_numpy(self.rewards[idx]).to(device, non_blocking=True).unsqueeze(1)
        next_states = torch.from_numpy(self.next_obs[idx]).to(device, non_blocking=True)
        terminated = torch.from_numpy(self.terminated[idx]).to(device, non_blocking=True).unsqueeze(1)
        gammas_n = torch.from_numpy(self.gammas_n[idx]).to(device, non_blocking=True).unsqueeze(1)
        weights_t = torch.from_numpy(weights.astype(np.float32)).to(device, non_blocking=True).unsqueeze(1)
        return states, actions, rewards, next_states, terminated, gammas_n, weights_t, idx

    def update_priorities(self, indices, td_errors):
        errs = np.abs(np.asarray(td_errors, dtype=np.float64).reshape(-1)) + self.priority_eps
        self.max_priority = max(self.max_priority, float(errs.max()))
        p_alphas = errs ** self.alpha
        _sumtree_batch_update_njit(self.tree, self.tree_cap, np.asarray(indices, dtype=np.int64), p_alphas)

    def state_dict(self):
        d = super().state_dict()
        d['tree'] = self.tree.copy()
        d['tree_cap'] = self.tree_cap
        d['max_priority'] = self.max_priority
        d['alpha'] = self.alpha
        return d

    def load_state_dict(self, d):
        super().load_state_dict(d)
        self.tree[:] = d['tree']
        self.tree_cap = int(d['tree_cap'])
        self.max_priority = float(d.get('max_priority', 1.0))
        self.alpha = float(d.get('alpha', self.alpha))


def deep_q_learning_rate(step, total_steps, params):
    base_lr = float(params['learning_rate'])
    if params.get('lr_schedule', 'constant') == 'cosine':
        min_lr = base_lr * float(params.get('lr_min_frac', 0.05))
        progress = min(1.0, max(0.0, step / max(1, total_steps)))
        return float(min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress)))
    return base_lr


def _uses_per(algorithm: str) -> bool:
    return 'PER' in algorithm


def _uses_double_q(algorithm: str) -> bool:
    return 'Double DQN' in algorithm


def _uses_dueling(algorithm: str) -> bool:
    return 'Dueling' in algorithm


def optimize_deep_q(model, target_model, optimizer, buffer, params, algorithm, step, total_steps):
    if buffer.size < params['batch_size']:
        return None
    use_per = _uses_per(algorithm)
    beta = 0.4 + 0.6 * min(1.0, step / max(1, total_steps)) if use_per else 1.0
    states, actions, rewards, next_states, terminated, gammas_n, weights, indices = buffer.sample(
        params['batch_size'], DEVICE, beta
    )
    current_q = model(states).gather(1, actions)
    with torch.no_grad():
        if _uses_double_q(algorithm):
            next_actions = model(next_states).argmax(dim=1, keepdim=True)
            next_q = target_model(next_states).gather(1, next_actions)
        else:
            next_q = target_model(next_states).max(dim=1, keepdim=True).values
        gamma_eff = torch.where(gammas_n > 0.0, gammas_n, torch.full_like(gammas_n, float(params['gamma'])))
        targets = rewards + gamma_eff * (1.0 - terminated) * next_q
    td_errors = targets - current_q
    individual_loss = nn.functional.smooth_l1_loss(current_q, targets, reduction='none')
    loss = (weights * individual_loss).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
    optimizer.step()
    if use_per:
        buffer.update_priorities(indices, td_errors.detach().abs().cpu().numpy())
    return float(loss.item())


def warm_sumtree_jit():
    """Compile SumTree Numba kernels once."""
    _t_warm = np.zeros(16, dtype=np.float64)
    _sumtree_update_njit(_t_warm, 8, 0, 1.0)
    _sumtree_sample_njit(_t_warm, 8, 1, 2, np.array([0.2, 0.7]))
    _sumtree_batch_update_njit(_t_warm, 8, np.array([0], dtype=np.int64), np.array([1.5]))


# ==================== BO4 SHARED DEEP-Q TRAINER ====================
# Settings and the training loop shared by the five DQN methods
# Published settings of RL Baselines3 Zoo for MountainCar-v0
DQN_BASE_PARAMS = {
    'learning_rate': 4e-3, 'gamma': 0.98, 'batch_size': 128,
    'buffer_size': 10_000, 'train_freq': 16, 'gradient_steps': 8,
    'target_update_interval': 600, 'exploration_fraction': 0.20,
    'exploration_final_eps': 0.07, 'n_step': 1, 'lr_schedule': 'constant'
}

# Best of the 20 tuning trials
DQN_OPTUNA_PARAMS = {
    'learning_rate': 0.0009456156590751609,
    'gamma': 0.9885094899071273,
    'batch_size': 256,
    'buffer_size': 50_000,
    'train_freq': 16,
    'gradient_steps': 8,
    'target_update_interval': 1000,
    'exploration_fraction': 0.15257180914484295,
    'exploration_final_eps': 0.03159277131298137,
    'n_step': 1,
    'lr_schedule': 'constant'
}

# Starting values; the tuning replaces all of them except the fixed ones (buffer, training frequency, gradient steps, lr_min_frac)
DUELING_DDQN_FALLBACK = {
    'learning_rate': 0.0009,
    'gamma': 0.990,
    'batch_size': 256,
    'buffer_size': 50_000,
    'train_freq': 16,
    'gradient_steps': 8,
    'target_update_interval': 1000,
    'exploration_fraction': 0.15,
    'exploration_final_eps': 0.025,
    'n_step': 3,
    'per_alpha': 0.6,
    'lr_schedule': 'cosine',
    'lr_min_frac': 0.05
}


def _flush_nstep_window(nstep_buf, buffer, gamma, full_flush=False):
    """Push 1 completed N-step transition (or flush all remaining at episode end)."""
    while nstep_buf and (full_flush or len(nstep_buf) >= nstep_buf.maxlen):
        R = 0.0
        g_pow = 1.0
        last_next = nstep_buf[0][3]
        last_term = False
        for (_, _, r_k, next_k, term_k) in nstep_buf:
            R += g_pow * r_k
            g_pow *= gamma
            last_next = next_k
            last_term = term_k
            if term_k:
                break
        s0, a0 = nstep_buf[0][0], nstep_buf[0][1]
        buffer.add(s0, a0, R, last_next, last_term, gamma_n=g_pow)
        nstep_buf.popleft()
        if not full_flush:
            break


def train_deep_q(algorithm, seed, params, total_steps, run_dir,
                 eval_every=None, eval_episodes=None,
                 final_episodes=None, optuna_trial=None,
                 resume=True, force_retrain=None):
    if force_retrain is None:
        force_retrain = FORCE_RETRAIN
    eval_every = int(DEEP_EVAL_EVERY if eval_every is None else eval_every)
    eval_episodes = int(DEEP_EVAL_EPISODES if eval_episodes is None else eval_episodes)
    final_episodes = int(DEEP_FINAL_EVAL_EPISODES if final_episodes is None else final_episodes)
    drive_run_dir = ensure_dir(run_dir)
    local_run_dir = work_dir_for(drive_run_dir)
    best_path = local_run_dir / 'best_model.pt'
    latest_path = local_run_dir / 'latest_checkpoint.pt'
    drive_metrics_path = drive_run_dir / 'final_metrics.json'
    metrics_path = local_run_dir / 'final_metrics.json'
    train_csv = local_run_dir / 'training_trace.csv'
    eval_csv = local_run_dir / 'evaluation_trace.csv'

    if optuna_trial is None and drive_metrics_path.exists() and (RUN_MODE == 'load' or not force_retrain):
        return read_json(drive_metrics_path)
    if optuna_trial is None:
        require_saved_result(drive_metrics_path)

    set_all_seeds(seed)
    arch = 'dueling' if _uses_dueling(algorithm) else 'standard'
    model = build_q_network(arch).to(DEVICE)
    target_model = build_q_network(arch).to(DEVICE)
    target_model.load_state_dict(model.state_dict()); target_model.eval()
    fast_actor = FastQInference(model)
    optimizer = optim.Adam(model.parameters(), lr=float(params['learning_rate']))
    buffer = (PrioritizedReplayBuffer(params['buffer_size'], alpha=float(params.get('per_alpha', 0.6)))
              if _uses_per(algorithm)
              else UniformReplayBuffer(params['buffer_size']))
    total = 0; episode_count = 0; best_reward = -np.inf
    eval_rows, train_rows = [], []

    if resume and latest_path.exists() and not force_retrain and optuna_trial is None:
        ck = torch.load(latest_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck['model']); target_model.load_state_dict(ck['target'])
        fast_actor.sync_from(model)
        optimizer.load_state_dict(ck['optimizer']); buffer.load_state_dict(ck['buffer'])
        total = int(ck['total_steps']); episode_count = int(ck['episode_count'])
        best_reward = float(ck['best_reward']); eval_rows = ck['eval_rows']; train_rows = ck['train_rows']
        np.random.set_state(ck['numpy_rng']); random.setstate(ck['python_rng']); torch.set_rng_state(ck['torch_rng'].cpu())
        if torch.cuda.is_available() and ck.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all([x.cpu() for x in ck['cuda_rng']])
        print(f'Resuming {algorithm}, seed={seed} from {total:,} steps.')

    get_gym_eval_starts(VALIDATION_SEED_BASE, eval_episodes)

    ep_rng = np.random.default_rng(int(seed) + 77_777)
    train_freq = int(params['train_freq'])
    grad_steps = int(params['gradient_steps'])
    target_upd = int(params['target_update_interval'])
    exp_frac = float(params['exploration_fraction'])
    exp_final = float(params['exploration_final_eps'])
    gamma = float(params['gamma'])
    n_step = max(1, int(params.get('n_step', 1)))
    decay_steps = max(1, int(total_steps * exp_frac))

    next_eval = ((total // eval_every) + 1) * eval_every
    start_time = time.time()
    pbar = tqdm(total=total_steps, initial=min(total, total_steps), desc=f'{algorithm} seed {seed}')
    try:
        while total < total_steps:
            pos = float(ep_rng.uniform(-0.6, -0.4))
            vel = 0.0
            ep_reward = 0.0; terminated = False; ep_steps = 0
            eps = exp_final
            cur_lr = deep_q_learning_rate(total, total_steps, params)
            nstep_buf = deque(maxlen=n_step) if n_step > 1 else None

            while ep_steps < MC_MAX_STEPS and not terminated:
                frac = total / decay_steps
                eps = exp_final if frac >= 1.0 else (1.0 + frac * (exp_final - 1.0))
                if np.random.random() < eps:
                    action = int(np.random.randint(N_ACTIONS))
                else:
                    action = fast_actor.greedy_action(pos, vel)

                next_pos, next_vel, terminated = _mc_step_scalar_njit(pos, vel, action)
                if n_step == 1:
                    buffer.add((pos, vel), action, -1.0, (next_pos, next_vel), terminated, gamma_n=gamma)
                else:
                    nstep_buf.append(((pos, vel), action, -1.0, (next_pos, next_vel), terminated))
                    if len(nstep_buf) == n_step:
                        _flush_nstep_window(nstep_buf, buffer, gamma, full_flush=False)

                pos, vel = next_pos, next_vel
                ep_reward -= 1.0; ep_steps += 1; total += 1

                if total >= LEARNING_STARTS and total % train_freq == 0:
                    cur_lr = deep_q_learning_rate(total, total_steps, params)
                    for pg in optimizer.param_groups:
                        pg['lr'] = cur_lr
                    for _ in range(grad_steps):
                        optimize_deep_q(model, target_model, optimizer, buffer, params, algorithm, total, total_steps)
                    fast_actor.sync_from(model)
                if total % target_upd == 0:
                    target_model.load_state_dict(model.state_dict())

            if n_step > 1 and nstep_buf:
                _flush_nstep_window(nstep_buf, buffer, gamma, full_flush=True)

            episode_count += 1
            train_rows.append({'episode': episode_count, 'timesteps': total, 'episode_reward': ep_reward, 'steps': ep_steps, 'epsilon': eps, 'learning_rate': cur_lr})
            pbar.update(min(total, total_steps) - pbar.n)

            if total >= next_eval:
                ev = evaluate_q_network(model, eval_episodes, VALIDATION_SEED_BASE, batched=True)
                row = {'timesteps': total, **{k: ev[k] for k in ['mean_reward', 'std_reward', 'success_rate', 'mean_steps']}}
                eval_rows.append(row)
                print(f'\n{algorithm} seed {seed} | {total:,} steps | reward={ev["mean_reward"]:.2f} ± {ev["std_reward"]:.2f} | success={ev["success_rate"]:.1%} | lr={cur_lr:.2e} ({time.time() - start_time:.1f}s)')
                if ev['mean_reward'] > best_reward:
                    best_reward = ev['mean_reward']
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'architecture': arch,
                        'algorithm': algorithm,
                        'train_seed': seed,
                        'timesteps': total,
                        'params': params,
                        'best_validation_reward': best_reward
                    }, best_path)
                pd.DataFrame(eval_rows).to_csv(eval_csv, index=False)
                if optuna_trial is not None:
                    optuna_trial.report(ev['mean_reward'], step=total)
                    if optuna_trial.should_prune():
                        pd.DataFrame(train_rows).to_csv(train_csv, index=False)
                        raise optuna.TrialPruned()
                else:
                    tmp = latest_path.with_suffix('.tmp')
                    ck = {'model': model.state_dict(), 'target': target_model.state_dict(), 'optimizer': optimizer.state_dict(), 'buffer': buffer.state_dict(),
                          'total_steps': total, 'episode_count': episode_count, 'best_reward': best_reward, 'eval_rows': eval_rows, 'train_rows': train_rows,
                          'numpy_rng': np.random.get_state(), 'python_rng': random.getstate(), 'torch_rng': torch.get_rng_state(),
                          'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
                    torch.save(ck, tmp); os.replace(tmp, latest_path)
                next_eval += eval_every
    finally:
        pbar.close()

    pd.DataFrame(train_rows).to_csv(train_csv, index=False)

    if optuna_trial is not None:
        sync_dir_to_drive(local_run_dir, drive_run_dir)
        return float(np.mean([x['mean_reward'] for x in eval_rows[-3:]]))

    if not best_path.exists():
        raise RuntimeError(f'No best checkpoint saved for {algorithm}, seed {seed}.')
    payload = torch.load(best_path, map_location=DEVICE, weights_only=False)
    best_model = build_q_network(payload.get('architecture', arch)).to(DEVICE)
    best_model.load_state_dict(payload['model_state_dict']); best_model.eval()
    final_ev = evaluate_q_network(best_model, final_episodes, TEST_SEED_BASE, batched=True)
    pd.DataFrame({'episode': np.arange(1, final_episodes + 1), 'reward': final_ev['rewards'], 'steps': final_ev['steps'], 'success': final_ev['successes']}).to_csv(local_run_dir / f'final_evaluation_{final_episodes}.csv', index=False)

    final_best_model_path = drive_run_dir / 'best_model.pt'
    result = {'algorithm': algorithm, 'architecture': arch, 'train_seed': int(seed), 'training_timesteps': int(total), 'training_episodes': int(episode_count),
              'best_checkpoint_timesteps': int(payload['timesteps']), 'best_validation_reward': float(best_reward),
              'final_mean_reward': final_ev['mean_reward'], 'final_std_reward': final_ev['std_reward'], 'success_rate': final_ev['success_rate'],
              'mean_steps': final_ev['mean_steps'], 'final_evaluation_episodes': int(final_episodes), 'final_test_seed_base': int(TEST_SEED_BASE),
              'training_seconds_this_run': float(time.time() - start_time), 'best_model_path': str(final_best_model_path), 'params': params}
    save_json(metrics_path, result)
    save_json(local_run_dir / 'config.json', {'algorithm': algorithm, 'architecture': arch, 'seed': seed, 'params': params, 'timesteps': total_steps})

    if CLEANUP_HEAVY_CHECKPOINTS_AFTER_COMPLETION and latest_path.exists():
        latest_path.unlink()
    sync_dir_to_drive(local_run_dir, drive_run_dir)

    del model, target_model, optimizer, buffer, best_model, fast_actor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def show_trainings(results):
    # One row per training: score of the kept version on the 1,000 test starts
    display(pd.DataFrame([{
        'Method': r['algorithm'], 'Seed': r['train_seed'], 'Training steps': f"{r['training_timesteps']:,}",
        'Best validation reward': round(r['best_validation_reward'], 2), 'Test reward': round(r['final_mean_reward'], 2),
        'Reached the flag (%)': round(100 * r['success_rate'], 1), 'Training time (min)': round(r['training_seconds_this_run'] / 60, 1),
    } for r in results]).style.hide(axis='index').format({'Best validation reward': '{:.2f}', 'Test reward': '{:.2f}', 'Reached the flag (%)': '{:.1f}', 'Training time (min)': '{:.1f}'}))


# ==================== BO4 TABLE HELPERS & DUELING OPTUNA ====================
def read_table(csv_name):
    require_saved_result(TABLES_DIR / csv_name)
    return pd.read_csv(TABLES_DIR / csv_name, float_precision='round_trip')


def best_settings(trials):
    # Settings of the best completed trial, as plain Python values
    row = trials[trials['state'] == 'COMPLETE'].sort_values('value').iloc[-1]
    return {c[len('params_'):]: getattr(row[c], 'item', lambda c=c: row[c])() for c in trials if c.startswith('params_')}


def show_study(name, trials):
    done = trials[trials['state'] == 'COMPLETE']
    best = done.loc[done['value'].idxmax()]
    hours = pd.to_timedelta(trials['duration']).dt.total_seconds().sum() / 3600
    print(f"{name}: {len(done)} of {len(trials)} trials completed, {(trials['state'] == 'PRUNED').sum()} pruned, "
          f"{hours:.2f} h in total. Best: trial {int(best['number'])}, objective {best['value']:.2f}")
    display(pd.DataFrame([best_settings(trials)]).style.hide(axis='index').format(precision=4))


def run_dueling_optuna_study():
    """Run Dueling DDQN Optuna study when RUN_MODE == 'train'."""
    if RUN_MODE == 'train' and RUN_BO4_DUELING_DDQN_OPTUNA:
        drive_duel_dir = ensure_dir(EXPERIMENTS_DIR / 'BO4_dueling_ddqn_optuna')
        local_duel_dir = ensure_dir(WORK_EXPERIMENTS_DIR / 'BO4_dueling_ddqn_optuna')
        drive_duel_db = drive_duel_dir / 'study.sqlite3'
        local_duel_db = local_duel_dir / 'study.sqlite3'
        if drive_duel_db.exists() and not local_duel_db.exists():
            shutil.copy2(drive_duel_db, local_duel_db)

        dueling_study = optuna.create_study(
            study_name='mountaincar_dueling_ddqn_v2_tpe',
            storage=f'sqlite:///{local_duel_db.as_posix()}',
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=20262000, multivariate=True),
            pruner=MedianPruner(n_startup_trials=4, n_warmup_steps=2),
            load_if_exists=True
        )

        def dueling_objective(trial):
            params = {
                'learning_rate': trial.suggest_float('learning_rate', 2e-4, 3e-3, log=True),
                'gamma': trial.suggest_float('gamma', 0.980, 0.997),
                'n_step': trial.suggest_categorical('n_step', [1, 3, 5]),
                'per_alpha': trial.suggest_float('per_alpha', 0.4, 0.7),
                'batch_size': trial.suggest_categorical('batch_size', [128, 256]),
                'buffer_size': 50_000,
                'train_freq': 16,
                'gradient_steps': 8,
                'target_update_interval': trial.suggest_categorical('target_update_interval', [500, 1000, 1500]),
                'exploration_fraction': trial.suggest_float('exploration_fraction', 0.10, 0.25),
                'exploration_final_eps': trial.suggest_float('exploration_final_eps', 0.01, 0.05),
                'lr_schedule': trial.suggest_categorical('lr_schedule', ['cosine', 'constant']),
                'lr_min_frac': 0.05
            }
            trial_dir = drive_duel_dir / 'trials' / f'trial_{trial.number:03d}'
            return train_deep_q('Dueling Double DQN + PER + N-step', 20262000 + trial.number, params,
                                DUELING_TRIAL_TIMESTEPS, trial_dir, eval_every=25_000, eval_episodes=50,
                                final_episodes=200, optuna_trial=trial, resume=False)

        for old_trial in dueling_study.trials:
            if old_trial.state == optuna.trial.TrialState.RUNNING:
                dueling_study.tell(old_trial.number, state=optuna.trial.TrialState.FAIL)
        resolved_d = sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for t in dueling_study.trials)
        rem_d = max(0, DUELING_OPTUNA_TRIALS - resolved_d)

        def _sync_duel_db_cb(study, trial):
            if local_duel_db.resolve() != drive_duel_db.resolve() and local_duel_db.exists():
                tmp_db = drive_duel_db.with_suffix('.sqlite3.tmp')
                shutil.copy2(local_duel_db, tmp_db)
                os.replace(tmp_db, drive_duel_db)

        if rem_d:
            dueling_study.optimize(dueling_objective, n_trials=rem_d, callbacks=[_sync_duel_db_cb], gc_after_trial=True)
        complete_d = [t for t in dueling_study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not complete_d:
            raise RuntimeError('Dueling DDQN Optuna has no completed trial.')
        best_duel_trial = max(complete_d, key=lambda t: t.value)
        save_json(drive_duel_dir / 'best_params.json', {'best_trial': best_duel_trial.number, 'objective': best_duel_trial.value, 'params': DUELING_DDQN_FALLBACK | best_duel_trial.params})
        if local_duel_db.resolve() != drive_duel_db.resolve() and local_duel_db.exists():
            shutil.copy2(local_duel_db, drive_duel_db)
        dueling_study.trials_dataframe().to_csv(TABLES_DIR / 'bo4_dueling_ddqn_optuna_trials.csv', index=False)


# ==================== BO4 PPO CALLBACKS, OPTUNA & SEED TRAINER ====================
# PPO: learning-rate schedule, evaluation on fixed starts, logging, environments
# Starting values; the tuning below replaces all of them except vf_coef, max_grad_norm and lr_min_frac
PPO_FALLBACK_PARAMS = {
    'learning_rate': 1e-3,
    'n_steps': 128,
    'batch_size': 128,
    'n_epochs': 8,
    'gamma': 0.99,
    'gae_lambda': 0.95,
    'clip_range': 0.2,
    'ent_coef': 0.005,
    'vf_coef': 0.5,
    'max_grad_norm': 0.5,
    'lr_min_frac': 0.10
}
PPO_N_ENVS = 16


def make_linear_lr_schedule(initial_lr: float, min_frac: float = 0.10):
    """Linearly anneal PPO learning rate from initial_lr down to initial_lr * min_frac."""
    init = float(initial_lr)
    floor = init * float(min_frac)
    def _schedule(progress_remaining: float) -> float:
        return floor + float(progress_remaining) * (init - floor)
    return _schedule


def _evaluate_ppo_batched(model, vecnorm_source, n_episodes=100, seed_base=None):
    if seed_base is None:
        seed_base = VALIDATION_SEED_BASE
    starts = get_gym_eval_starts(seed_base, n_episodes)
    obs_rms = vecnorm_source.obs_rms
    clip_obs = float(getattr(vecnorm_source, 'clip_obs', 10.0))
    eps_rms = float(getattr(vecnorm_source, 'epsilon', 1e-8))
    norm_obs = bool(getattr(vecnorm_source, 'norm_obs', True))

    pos = starts.copy()
    vel = np.zeros(n_episodes, dtype=np.float64)
    steps = np.zeros(n_episodes, dtype=np.int64)
    terminated = np.zeros(n_episodes, dtype=bool)
    alive = np.ones(n_episodes, dtype=bool)

    for _ in range(MC_MAX_STEPS):
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            break
        obs_batch = np.stack((pos[idx], vel[idx]), axis=1).astype(np.float32)
        if norm_obs and obs_rms is not None:
            obs_batch = np.clip((obs_batch - obs_rms.mean) / np.sqrt(obs_rms.var + eps_rms), -clip_obs, clip_obs).astype(np.float32)
        actions, _ = model.predict(obs_batch, deterministic=True)
        actions = np.asarray(actions, dtype=np.int64).reshape(-1)

        v_new = np.clip(vel[idx] + (actions - 1) * MC_FORCE - MC_GRAVITY * np.cos(3.0 * pos[idx]), -MC_VEL_MAX, MC_VEL_MAX)
        p_new = np.clip(pos[idx] + v_new, MC_POS_MIN, MC_POS_MAX)
        v_new = np.where((p_new == MC_POS_MIN) & (v_new < 0.0), 0.0, v_new)
        term_now = (p_new >= MC_GOAL_POS) & (v_new >= 0.0)

        pos[idx] = p_new
        vel[idx] = v_new
        steps[idx] += 1
        terminated[idx] = term_now
        alive[idx] = ~term_now

    rewards = -steps.astype(np.float64)
    successes = terminated.astype(np.float64)
    return {
        'rewards': rewards.tolist(),
        'steps': steps.tolist(),
        'successes': successes.tolist(),
        'mean_reward': float(np.mean(rewards)),
        'std_reward': float(np.std(rewards, ddof=1)) if len(rewards) > 1 else 0.0,
        'success_rate': float(np.mean(successes)),
        'mean_steps': float(np.mean(steps))
    }


class PPOProjectCallback(BaseCallback):
    def __init__(self, run_dir, run_seed,
                 eval_freq=25_000, eval_episodes=100,
                 seed_base=None, optuna_trial=None, verbose=0):
        if seed_base is None:
            seed_base = VALIDATION_SEED_BASE
        super().__init__(verbose)
        self.run_dir = Path(run_dir)
        self.run_seed = int(run_seed)
        self.eval_freq = int(eval_freq)
        self.eval_episodes = int(eval_episodes)
        self.seed_base = int(seed_base)
        self.optuna_trial = optuna_trial
        self.next_eval = self.eval_freq
        self.best = -np.inf
        self.rows = []
        self.pruned = False

    def _on_step(self):
        if self.num_timesteps < self.next_eval:
            return True

        metrics = _evaluate_ppo_batched(self.model, self.training_env, self.eval_episodes, self.seed_base)
        row = {
            'timesteps': int(self.num_timesteps),
            'mean_reward': metrics['mean_reward'],
            'std_reward': metrics['std_reward'],
            'success_rate': metrics['success_rate'],
            'mean_steps': metrics['mean_steps']
        }
        self.rows.append(row)

        if self.optuna_trial is None:
            print(
                f"\nPPO seed {self.run_seed} | {self.num_timesteps:,} steps | "
                f"reward={metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f} | "
                f"success={metrics['success_rate']:.1%}"
            )
            if metrics['mean_reward'] > self.best:
                self.best = metrics['mean_reward']
                self.model.save(str(self.run_dir / 'best_model.zip'))
                self.training_env.save(str(self.run_dir / 'best_vecnormalize.pkl'))
            self.model.save(str(self.run_dir / 'latest_model.zip'))
            self.training_env.save(str(self.run_dir / 'latest_vecnormalize.pkl'))
            pd.DataFrame(self.rows).to_csv(self.run_dir / 'evaluation_trace.csv', index=False)
        else:
            self.best = max(self.best, metrics['mean_reward'])
            self.optuna_trial.report(metrics['mean_reward'], step=int(self.num_timesteps))
            if self.optuna_trial.should_prune():
                self.pruned = True
                return False

        self.next_eval += self.eval_freq
        return True


class PPOEpisodeRewardCallback(BaseCallback):
    def __init__(self, run_dir, flush_every=250, verbose=0):
        super().__init__(verbose)
        self.trace_path = Path(run_dir) / 'ppo_training_trace.csv'
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.flush_every = int(flush_every)
        self.episode_count = 0
        self._buffer = []
        if self.trace_path.exists() and self.trace_path.stat().st_size > 0:
            previous = pd.read_csv(self.trace_path)
            if not previous.empty and 'episode' in previous.columns:
                self.episode_count = int(previous['episode'].max())

    def _flush(self):
        if not self._buffer:
            return
        write_header = not self.trace_path.exists() or self.trace_path.stat().st_size == 0
        pd.DataFrame(self._buffer).to_csv(self.trace_path, mode='a', header=write_header, index=False)
        self._buffer.clear()

    def _on_step(self):
        for info in self.locals.get('infos', []):
            episode_info = info.get('episode')
            if episode_info is None:
                continue
            self.episode_count += 1
            self._buffer.append({
                'episode': self.episode_count,
                'timesteps': int(self.num_timesteps),
                'reward': float(episode_info['r']),
                'steps': int(episode_info['l'])
            })
        if len(self._buffer) >= self.flush_every:
            self._flush()
        return True

    def _on_training_end(self):
        self._flush()


def _make_ppo_vec_env(seed, gamma, n_envs=None):
    if n_envs is None:
        n_envs = PPO_N_ENVS
    def make_monitored(rank):
        def _init():
            env = Monitor(gym.make(ENV_ID))
            env.reset(seed=int(seed) + int(rank))
            env.action_space.seed(int(seed) + int(rank))
            return env
        return _init
    base_env = DummyVecEnv([make_monitored(rank) for rank in range(n_envs)])
    return VecNormalize(base_env, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=float(gamma))


def evaluate_ppo_model(model_path, vecnorm_path,
                       n_episodes=None,
                       seed_base=None):
    if n_episodes is None:
        n_episodes = DEEP_FINAL_EVAL_EPISODES
    if seed_base is None:
        seed_base = TEST_SEED_BASE
    base_env = DummyVecEnv([lambda: gym.make(ENV_ID)])
    env = VecNormalize.load(str(vecnorm_path), base_env)
    env.training = False
    env.norm_reward = False
    model = PPO.load(str(model_path), device='cpu')
    try:
        return _evaluate_ppo_batched(model, env, n_episodes=n_episodes, seed_base=seed_base)
    finally:
        env.close()


def run_ppo_optuna_study():
    """Run PPO Optuna study when RUN_MODE == 'train'."""
    # PPO tuning: 15 trials of up to 150,000 steps, 8 settings; runs only in "train" mode
    if RUN_MODE == 'train' and RUN_BO4_PPO_OPTUNA:
        get_gym_eval_starts(VALIDATION_SEED_BASE, 100)
        drive_ppo_opt_dir = ensure_dir(EXPERIMENTS_DIR / 'BO4_ppo_optuna')
        local_ppo_opt_dir = ensure_dir(WORK_EXPERIMENTS_DIR / 'BO4_ppo_optuna')
        drive_ppo_db = drive_ppo_opt_dir / 'study.sqlite3'
        local_ppo_db = local_ppo_opt_dir / 'study.sqlite3'
        if drive_ppo_db.exists() and not local_ppo_db.exists():
            shutil.copy2(drive_ppo_db, local_ppo_db)

        PPO_STUDY = optuna.create_study(
            study_name='mountaincar_ppo_v2_tpe',
            storage=f'sqlite:///{local_ppo_db.as_posix()}',
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=20263000, multivariate=True),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=2),
            load_if_exists=True
        )
        for old_t in PPO_STUDY.trials:
            if old_t.state == optuna.trial.TrialState.RUNNING:
                PPO_STUDY.tell(old_t.number, state=optuna.trial.TrialState.FAIL)

        def ppo_objective(trial):
            n_steps = int(trial.suggest_categorical('n_steps', [32, 64, 128, 256]))
            batch_size = int(trial.suggest_categorical('batch_size', [64, 128, 256]))
            rollout_size = n_steps * PPO_N_ENVS
            if batch_size > rollout_size:
                batch_size = rollout_size
            params = {
                'learning_rate': float(trial.suggest_float('learning_rate', 1e-4, 3e-3, log=True)),
                'n_steps': n_steps,
                'batch_size': batch_size,
                'n_epochs': int(trial.suggest_categorical('n_epochs', [4, 8, 10])),
                'gamma': float(trial.suggest_float('gamma', 0.980, 0.999)),
                'gae_lambda': float(trial.suggest_float('gae_lambda', 0.90, 0.99)),
                'clip_range': float(trial.suggest_float('clip_range', 0.15, 0.30)),
                'ent_coef': float(trial.suggest_float('ent_coef', 0.0, 0.02)),
                'vf_coef': 0.5,
                'max_grad_norm': 0.5,
                'lr_min_frac': 0.10
            }
            seed = 20263000 + trial.number
            trial_dir = ensure_dir(local_ppo_opt_dir / 'trials' / f'trial_{trial.number:03d}')
            env = _make_ppo_vec_env(seed, params['gamma'])
            try:
                model = PPO(
                    'MlpPolicy', env,
                    learning_rate=make_linear_lr_schedule(params['learning_rate'], params['lr_min_frac']),
                    n_steps=params['n_steps'],
                    batch_size=params['batch_size'],
                    n_epochs=params['n_epochs'],
                    gamma=params['gamma'],
                    gae_lambda=params['gae_lambda'],
                    clip_range=params['clip_range'],
                    ent_coef=params['ent_coef'],
                    vf_coef=params['vf_coef'],
                    max_grad_norm=params['max_grad_norm'],
                    policy_kwargs={'net_arch': {'pi': [256, 256], 'vf': [256, 256]}, 'ortho_init': False},
                    seed=seed, verbose=0, device='cpu'
                )
                cb = PPOProjectCallback(
                    trial_dir, run_seed=seed, eval_freq=25_000, eval_episodes=50,
                    seed_base=VALIDATION_SEED_BASE, optuna_trial=trial
                )
                model.learn(total_timesteps=PPO_TRIAL_TIMESTEPS, callback=cb, progress_bar=False)
                if cb.pruned:
                    raise optuna.TrialPruned()
                vals = [r['mean_reward'] for r in cb.rows]
                return float(0.5 * max(vals) + 0.5 * np.mean(vals[-2:])) if vals else -200.0
            finally:
                env.close()

        resolved_p = sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for t in PPO_STUDY.trials)
        rem_p = max(0, PPO_OPTUNA_TRIALS - resolved_p)

        def _sync_ppo_db_cb(study, trial):
            if local_ppo_db.resolve() != drive_ppo_db.resolve() and local_ppo_db.exists():
                tmp_db = drive_ppo_db.with_suffix('.sqlite3.tmp')
                shutil.copy2(local_ppo_db, tmp_db)
                os.replace(tmp_db, drive_ppo_db)

        if rem_p:
            PPO_STUDY.optimize(ppo_objective, n_trials=rem_p, callbacks=[_sync_ppo_db_cb], gc_after_trial=True)

        complete_p = [t for t in PPO_STUDY.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if complete_p:
            best_p = max(complete_p, key=lambda t: t.value)
            save_json(drive_ppo_opt_dir / 'best_params.json', {'best_trial': best_p.number, 'objective': best_p.value, 'params': PPO_FALLBACK_PARAMS | best_p.params})
            if local_ppo_db.resolve() != drive_ppo_db.resolve() and local_ppo_db.exists():
                shutil.copy2(local_ppo_db, drive_ppo_db)
            PPO_STUDY.trials_dataframe().to_csv(TABLES_DIR / 'bo4_ppo_optuna_trials.csv', index=False)


# Three PPO trainings of 400,000 steps with the best settings
def train_ppo_seed(seed):
    drive_run_dir = ensure_dir(EXPERIMENTS_DIR / 'BO4_ppo' / f'seed_{seed}')
    local_run_dir = work_dir_for(drive_run_dir)
    drive_metrics_path = drive_run_dir / 'final_metrics.json'
    metrics_path = local_run_dir / 'final_metrics.json'
    latest_model_path = local_run_dir / 'latest_model.zip'
    latest_norm_path = local_run_dir / 'latest_vecnormalize.pkl'
    evaluation_trace_path = local_run_dir / 'evaluation_trace.csv'

    force_fresh = bool(FORCE_RETRAIN or PPO_FORCE_RETRAIN)
    if drive_metrics_path.exists() and (RUN_MODE == 'load' or not force_fresh):
        return read_json(drive_metrics_path)
    require_saved_result(drive_metrics_path)

    if force_fresh:
        for base in (local_run_dir, drive_run_dir):
            for fname in ['final_metrics.json', 'ppo_training_trace.csv', 'latest_model.zip',
                          'latest_vecnormalize.pkl', 'best_model.zip', 'best_vecnormalize.pkl',
                          'last_model.zip', 'last_vecnormalize.pkl', 'evaluation_trace.csv',
                          'final_evaluation_1000.csv']:
                p = base / fname
                if p.exists():
                    p.unlink()

    if latest_model_path.exists() and latest_norm_path.exists() and not force_fresh:
        base_env = DummyVecEnv([lambda r=r: Monitor(gym.make(ENV_ID)) for r in range(PPO_N_ENVS)])
        train_env = VecNormalize.load(str(latest_norm_path), base_env)
        train_env.training = True
        train_env.norm_reward = False
    else:
        train_env = _make_ppo_vec_env(seed, PPO_PARAMS['gamma'])

    ppo_device = 'cpu'
    started = time.time()
    try:
        if latest_model_path.exists() and latest_norm_path.exists() and not force_fresh:
            model = PPO.load(str(latest_model_path), env=train_env, device=ppo_device)
            print(f'Resuming PPO seed {seed} from {model.num_timesteps:,} timesteps.')
        else:
            model = PPO(
                'MlpPolicy',
                train_env,
                learning_rate=make_linear_lr_schedule(PPO_PARAMS['learning_rate'], PPO_PARAMS.get('lr_min_frac', 0.10)),
                n_steps=int(PPO_PARAMS['n_steps']),
                batch_size=int(PPO_PARAMS['batch_size']),
                n_epochs=int(PPO_PARAMS['n_epochs']),
                gamma=float(PPO_PARAMS['gamma']),
                gae_lambda=float(PPO_PARAMS['gae_lambda']),
                clip_range=float(PPO_PARAMS['clip_range']),
                ent_coef=float(PPO_PARAMS['ent_coef']),
                vf_coef=float(PPO_PARAMS.get('vf_coef', 0.5)),
                max_grad_norm=float(PPO_PARAMS.get('max_grad_norm', 0.5)),
                policy_kwargs={'net_arch': {'pi': [256, 256], 'vf': [256, 256]}, 'ortho_init': False},
                seed=int(seed),
                verbose=0,
                device=ppo_device
            )

        eval_callback = PPOProjectCallback(
            local_run_dir, run_seed=seed,
            eval_freq=DEEP_EVAL_EVERY, eval_episodes=DEEP_EVAL_EPISODES,
            seed_base=VALIDATION_SEED_BASE
        )
        if evaluation_trace_path.exists() and not force_fresh:
            old_eval = pd.read_csv(evaluation_trace_path)
            if not old_eval.empty:
                eval_callback.rows = old_eval.to_dict('records')
                eval_callback.best = float(old_eval['mean_reward'].max())

        already_trained = int(model.num_timesteps)
        eval_callback.next_eval = ((already_trained // DEEP_EVAL_EVERY) + 1) * DEEP_EVAL_EVERY
        episode_callback = PPOEpisodeRewardCallback(local_run_dir, flush_every=250)
        remaining_steps = max(0, int(PPO_TIMESTEPS) - already_trained)

        if remaining_steps > 0:
            model.learn(
                total_timesteps=remaining_steps,
                callback=CallbackList([eval_callback, episode_callback]),
                reset_num_timesteps=False,
                progress_bar=False
            )

        model.save(str(local_run_dir / 'last_model.zip'))
        train_env.save(str(local_run_dir / 'last_vecnormalize.pkl'))
        if not (local_run_dir / 'best_model.zip').exists():
            model.save(str(local_run_dir / 'best_model.zip'))
            train_env.save(str(local_run_dir / 'best_vecnormalize.pkl'))
        training_timesteps = int(model.num_timesteps)
    finally:
        train_env.close()

    final = evaluate_ppo_model(
        local_run_dir / 'best_model.zip',
        local_run_dir / 'best_vecnormalize.pkl',
        DEEP_FINAL_EVAL_EPISODES,
        TEST_SEED_BASE
    )
    pd.DataFrame({
        'episode': np.arange(1, DEEP_FINAL_EVAL_EPISODES + 1),
        'reward': final['rewards'], 'steps': final['steps'], 'success': final['successes']
    }).to_csv(local_run_dir / 'final_evaluation_1000.csv', index=False)

    result = {
        'algorithm': 'PPO',
        'train_seed': int(seed),
        'training_timesteps': training_timesteps,
        'best_validation_reward': float(eval_callback.best),
        'final_mean_reward': final['mean_reward'],
        'final_std_reward': final['std_reward'],
        'success_rate': final['success_rate'],
        'mean_steps': final['mean_steps'],
        'final_evaluation_episodes': DEEP_FINAL_EVAL_EPISODES,
        'final_test_seed_base': TEST_SEED_BASE,
        'training_seconds_this_run': float(time.time() - started),
        'best_model_path': str(drive_run_dir / 'best_model.zip'),
        'best_vecnormalize_path': str(drive_run_dir / 'best_vecnormalize.pkl'),
        'params': PPO_PARAMS
    }
    save_json(metrics_path, result)
    sync_dir_to_drive(local_run_dir, drive_run_dir)
    print(f'PPO seed {seed} finished in {time.time() - started:.1f}s | final_mean_reward={final["mean_reward"]:.2f}')
    return result
