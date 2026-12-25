from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "assets" / "configurations" / "agents.json"
DEVICE = torch.device("cpu")


class QNetwork(nn.Module):
    """Architecture copied from the project's BO4 QNetwork."""
    def __init__(self, input_dim: int = 2, hidden_sizes: tuple[int, int] = (256, 256), output_dim: int = 3):
        super().__init__()
        layers: list[nn.Module] = []
        d = input_dim
        for h in hidden_sizes:
            layers.extend([nn.Linear(d, h), nn.ReLU()])
            d = h
        layers.append(nn.Linear(d, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DuelingQNetwork(nn.Module):
    """Architecture copied from the project's BO4 DuelingQNetwork."""
    def __init__(self):
        super().__init__()
        self.feature = nn.Sequential(nn.Linear(2, 256), nn.ReLU())
        self.value_stream = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
        self.adv_stream = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.feature(x)
        adv = self.adv_stream(h)
        return self.value_stream(h) + adv - adv.mean(1, keepdim=True)


def load_registry() -> dict:
    with REGISTRY_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_asset(relative_path: str) -> Path:
    path = (ROOT / relative_path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Invalid model path in the registry.")
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {relative_path}")
    return path


def load_agent(
    agent_key: str,
    registry: dict | None = None,
    render_mode: str | None = None,
) -> dict[str, Any]:
    registry = registry or load_registry()
    try:
        spec = registry["agents"][agent_key]
    except KeyError as exc:
        raise KeyError(f"Unknown agent: {agent_key}") from exc

    model_type = spec["model_type"]
    model_path = resolve_asset(spec["model_path"])

    if model_type == "q_table":
        with np.load(model_path, allow_pickle=False) as data:
            if "q_table" not in data.files:
                raise ValueError(f"The Q-table file has no 'q_table' array: {model_path.name}")
            q_table = np.asarray(data["q_table"], dtype=np.float64)
        expected_bins = int(spec["n_bins"])
        if q_table.shape != (expected_bins, expected_bins, 3):
            raise ValueError(f"Unexpected Q-table shape {q_table.shape}; expected {(expected_bins, expected_bins, 3)}")
        return {"spec": spec, "model": q_table, "rng": np.random.default_rng(0)}

    if model_type == "dqn":
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=True)
        state_dict = checkpoint.get("model_state_dict")
        if state_dict is None:
            raise ValueError(f"No model_state_dict in {model_path.name}")
        model = (DuelingQNetwork() if checkpoint.get("architecture") == "dueling" else QNetwork()).to(DEVICE)
        model.load_state_dict(state_dict)
        model.eval()
        return {"spec": spec, "model": model}

    if model_type == "ppo":
        try:
            from stable_baselines3 import PPO
            from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        except ImportError as exc:
            raise RuntimeError("PPO dependencies are missing. Install requirements.txt.") from exc
        vecnorm_path = resolve_asset(spec["vecnormalize_path"])
        base_env = DummyVecEnv([lambda: gym.make(registry["environment"], render_mode=render_mode)])
        try:
            vec_env = VecNormalize.load(str(vecnorm_path), base_env)
            vec_env.training = False
            vec_env.norm_reward = False
            # the saved learning-rate schedule is code of another Python version; it is only used for training
            model = PPO.load(str(model_path), device="cpu", custom_objects=dict(learning_rate=0.0, lr_schedule=lambda _: 0.0, clip_range=lambda _: 0.2))
        except Exception:
            base_env.close()
            raise
        return {"spec": spec, "model": model, "vec_env": vec_env}

    raise ValueError(f"Unsupported model type: {model_type}")


def _discretize(obs: np.ndarray, low: np.ndarray, high: np.ndarray, n_bins: int) -> tuple[int, int]:
    idx = np.floor((np.asarray(obs, dtype=np.float64) - low) / (high - low) * n_bins).astype(int)
    idx = np.clip(idx, 0, n_bins - 1)
    return int(idx[0]), int(idx[1])


def _action(agent: dict[str, Any], obs: np.ndarray, low: np.ndarray, high: np.ndarray) -> int:
    spec = agent["spec"]
    if spec["model_type"] == "q_table":
        q_table = agent["model"]
        state = _discretize(obs, low, high, int(spec["n_bins"]))
        values = q_table[state[0], state[1], :]
        # As in the notebook: almost equal values are a tie, settled at random. Always taking the first one makes Expected SARSA fail.
        return int(agent["rng"].choice(np.flatnonzero(np.isclose(values, values.max()))))
    if spec["model_type"] == "dqn":
        with torch.inference_mode():
            x = torch.as_tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            return int(agent["model"](x).argmax(dim=1).item())
    raise ValueError("PPO actions are selected through the VecNormalize environment.")


def evaluate_agent(
    agent_key: str,
    n_episodes: int,
    seed_base: int,
    progress_callback: Callable[[int, int], None] | None = None,
    registry: dict | None = None,
) -> dict[str, Any]:
    """Evaluate a saved deterministic policy. This function never trains or updates weights."""
    if n_episodes < 1:
        raise ValueError("n_episodes must be at least 1")
    registry = registry or load_registry()
    agent = load_agent(agent_key, registry)
    spec = agent["spec"]
    env_id = registry["environment"]
    rewards: list[float] = []
    steps_list: list[int] = []
    successes: list[float] = []

    if spec["model_type"] == "ppo":
        vec_env = agent["vec_env"]
        try:
            for episode in range(n_episodes):
                vec_env.seed(int(seed_base) + episode)
                obs = vec_env.reset()
                total_reward = 0.0
                steps = 0
                done = False
                success = False
                while not done:
                    action, _ = agent["model"].predict(obs, deterministic=True)
                    obs, reward, dones, infos = vec_env.step(action)
                    total_reward += float(reward[0])
                    steps += 1
                    done = bool(dones[0])
                    if done:
                        success = not bool(infos[0].get("TimeLimit.truncated", False))
                rewards.append(total_reward)
                steps_list.append(steps)
                successes.append(float(success))
                if progress_callback:
                    progress_callback(episode + 1, n_episodes)
        finally:
            vec_env.close()
    else:
        env = gym.make(env_id)
        try:
            low = env.observation_space.low.astype(np.float64)
            high = env.observation_space.high.astype(np.float64)
            for episode in range(n_episodes):
                obs, _ = env.reset(seed=int(seed_base) + episode)
                total_reward = 0.0
                steps = 0
                terminated = False
                truncated = False
                while not (terminated or truncated):
                    action = _action(agent, obs, low, high)
                    obs, reward, terminated, truncated, _ = env.step(action)
                    total_reward += float(reward)
                    steps += 1
                rewards.append(total_reward)
                steps_list.append(steps)
                successes.append(float(terminated))
                if progress_callback:
                    progress_callback(episode + 1, n_episodes)
        finally:
            env.close()

    arr = np.asarray(rewards, dtype=np.float64)
    return {
        "agent_key": agent_key,
        "algorithm": spec["name"],
        "episodes": int(n_episodes),
        "seed_base": int(seed_base),
        "mean_reward": float(arr.mean()),
        "std_reward": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "median_reward": float(np.median(arr)),
        "best_reward": float(arr.max()),
        "worst_reward": float(arr.min()),
        "success_rate": float(np.mean(successes)),
        "mean_steps": float(np.mean(steps_list)),
        "episode_rewards": rewards,
        "episode_steps": steps_list,
        "episode_successes": successes,
    }


def watch_agent_episode(
    agent_key: str,
    seed: int,
    frame_callback: Callable[[dict[str, Any]], None],
    registry: dict | None = None,
) -> dict[str, Any]:
    """Run one saved deterministic policy and publish real environment frames."""
    registry = registry or load_registry()
    agent = load_agent(agent_key, registry, render_mode="rgb_array")
    spec = agent["spec"]
    total_reward = 0.0
    steps = 0
    terminated = False
    truncated = False

    def publish(obs: np.ndarray, reward: float, frame: np.ndarray) -> None:
        frame_callback({
            "position": float(obs[0]),
            "velocity": float(obs[1]),
            "reward": reward,
            "total_reward": total_reward,
            "step": steps,
            "terminated": terminated,
            "truncated": truncated,
            "frame": frame,
        })

    if spec["model_type"] == "ppo":
        vec_env = agent["vec_env"]
        render_env = None
        try:
            render_env = gym.make(registry["environment"], render_mode="rgb_array")
            vec_env.seed(int(seed))
            obs = vec_env.reset()
            render_obs, _ = render_env.reset(seed=int(seed))
            publish(render_obs, 0.0, render_env.render())
            done = False
            while not done:
                action, _ = agent["model"].predict(obs, deterministic=True)
                obs, rewards, dones, infos = vec_env.step(action)
                render_obs, _, render_terminated, render_truncated, _ = render_env.step(int(action[0]))
                reward = float(rewards[0])
                total_reward += reward
                steps += 1
                done = bool(dones[0])
                truncated = bool(render_truncated)
                terminated = bool(render_terminated)
                publish(render_obs, reward, render_env.render())
        finally:
            try:
                if render_env is not None:
                    render_env.close()
            finally:
                vec_env.close()
    else:
        env = gym.make(registry["environment"], render_mode="rgb_array")
        try:
            low = env.observation_space.low.astype(np.float64)
            high = env.observation_space.high.astype(np.float64)
            obs, _ = env.reset(seed=int(seed))
            publish(obs, 0.0, env.render())
            while not (terminated or truncated):
                action = _action(agent, obs, low, high)
                obs, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)
                steps += 1
                publish(obs, float(reward), env.render())
        finally:
            env.close()

    return {
        "agent_key": agent_key,
        "algorithm": spec["name"],
        "seed": int(seed),
        "total_reward": total_reward,
        "steps": steps,
        "success": terminated,
        "terminated": terminated,
        "truncated": truncated,
    }
