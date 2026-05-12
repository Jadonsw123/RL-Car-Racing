"""
Local DQN training script for Gymnasium CarRacing-v3.

This version is designed for running overnight on a normal Windows laptop.
It trains from scratch by default, saves checkpoints, saves the final model,
and can resume training from the saved final model.

Recommended setup in PowerShell:

    mkdir car-racing-rl
    cd car-racing-rl
    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip setuptools wheel
    pip install swig
    pip install stable-baselines3 "gymnasium[box2d]" opencv-python tensorboard moviepy

Run training:

    python train_dqn_car_racing.py --timesteps 750000

Resume training:

    python train_dqn_car_racing.py --resume --timesteps 250000

Evaluate best model on 100 tracks:

    python train_dqn_car_racing.py --eval-only --eval-episodes 100

Record a video:

    python train_dqn_car_racing.py --video

TensorBoard:

    tensorboard --logdir car_racing_runs\dqn_custom_actions_local\tensorboard
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from gymnasium import spaces
from gymnasium.wrappers import GrayscaleObservation, ResizeObservation

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage, VecVideoRecorder


ENV_ID = "CarRacing-v3"
SEED = 42

TOTAL_TIMESTEPS = 750_000
N_EVAL_EPISODES = 100

FRAME_SIZE = 84
FRAME_STACK = 4
ACTION_REPEAT = 2

BUFFER_SIZE = 200_000
LEARNING_STARTS = 20_000
BATCH_SIZE = 64
TRAIN_FREQ = 4
GRADIENT_STEPS = 1
TARGET_UPDATE_INTERVAL = 10_000
LEARNING_RATE = 2.5e-4
GAMMA = 0.99

EXPLORATION_FRACTION = 0.25
EXPLORATION_INITIAL_EPS = 1.0
EXPLORATION_FINAL_EPS = 0.03

RUN_NAME = "dqn_custom_actions_local"
BASE_DIR = Path("car_racing_runs") / RUN_NAME
MODEL_DIR = BASE_DIR / "models"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
TENSORBOARD_DIR = BASE_DIR / "tensorboard"
VIDEO_DIR = BASE_DIR / "videos"
RESULTS_DIR = BASE_DIR / "results"

BEST_MODEL_DIR = MODEL_DIR / "best_model"
FINAL_MODEL_PATH = MODEL_DIR / "final_model.zip"
FINAL_REPLAY_BUFFER_PATH = MODEL_DIR / "final_model.replay_buffer.pkl"
BEST_MODEL_PATH = BEST_MODEL_DIR / "best_model.zip"

CHECKPOINT_FREQ = 50_000
EVAL_FREQ = 50_000
N_EVAL_DURING_TRAINING = 5
MAX_EPISODE_STEPS = 1000

# Intel Iris Xe is not a CUDA GPU, so use CPU.
DEVICE = "cpu"


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


class DiscreteCarRacingActions(gym.ActionWrapper):
    """
    Converts CarRacing's continuous action space into a small discrete action set.

    Original continuous action:
        [steering, gas, brake]
        steering in [-1, 1], gas in [0, 1], brake in [0, 1]
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)

        self.actions = np.array(
            [
                [0.0, 0.0, 0.0],      # 0 coast
                [0.0, 1.0, 0.0],      # 1 gas
                [-1.0, 0.0, 0.0],     # 2 hard left
                [1.0, 0.0, 0.0],      # 3 hard right
                [-0.5, 0.6, 0.0],     # 4 left + gas
                [0.5, 0.6, 0.0],      # 5 right + gas
                [-1.0, 0.4, 0.0],     # 6 hard left + light gas
                [1.0, 0.4, 0.0],      # 7 hard right + light gas
                [0.0, 0.0, 0.8],      # 8 brake
                [0.0, 0.3, 0.0],      # 9 light gas
            ],
            dtype=np.float32,
        )

        self.action_space = spaces.Discrete(len(self.actions))

    def action(self, act: int) -> np.ndarray:
        return self.actions[int(act)]


class ActionRepeat(gym.Wrapper):
    """
    Repeats the same action for N environment steps.
    """

    def __init__(self, env: gym.Env, repeat: int = 1):
        super().__init__(env)
        self.repeat = int(repeat)
        if self.repeat < 1:
            raise ValueError("repeat must be >= 1")

    def step(self, action: Any):
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}

        for _ in range(self.repeat):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += float(reward)
            if terminated or truncated:
                break

        return obs, total_reward, terminated, truncated, info


class EpisodeStepLimit(gym.Wrapper):
    """
    Adds a step cap for safety/consistency.
    """

    def __init__(self, env: gym.Env, max_steps: int = 1000):
        super().__init__(env)
        self.max_steps = int(max_steps)
        self.steps = 0

    def reset(self, **kwargs):
        self.steps = 0
        return self.env.reset(**kwargs)

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.steps += 1

        if self.steps >= self.max_steps:
            truncated = True

        return obs, reward, terminated, truncated, info


def make_single_env(seed: int, render_mode: str | None = None, monitor_dir: Path | None = None):
    """
    Creates one wrapped Gymnasium CarRacing-v3 env.
    """

    def _init():
        env = gym.make(ENV_ID, render_mode=render_mode)
        env = DiscreteCarRacingActions(env)
        env = ActionRepeat(env, repeat=ACTION_REPEAT)
        env = EpisodeStepLimit(env, max_steps=MAX_EPISODE_STEPS)
        env = ResizeObservation(env, (FRAME_SIZE, FRAME_SIZE))
        env = GrayscaleObservation(env, keep_dim=True)

        if monitor_dir is not None:
            monitor_dir.mkdir(parents=True, exist_ok=True)
            env = Monitor(env, filename=str(monitor_dir / f"monitor_{seed}.csv"))
        else:
            env = Monitor(env)

        env.reset(seed=seed)
        return env

    return _init


def make_vec_env(seed: int, render_mode: str | None = None, monitor_dir: Path | None = None):
    """
    Creates a vectorized env with frame stacking and channel-first format for CnnPolicy.
    """
    env = DummyVecEnv([make_single_env(seed=seed, render_mode=render_mode, monitor_dir=monitor_dir)])
    env = VecFrameStack(env, n_stack=FRAME_STACK, channels_order="last")
    env = VecTransposeImage(env)
    return env


class TimeAndPathCallback(BaseCallback):
    def __init__(self, print_freq: int = 50_000):
        super().__init__()
        self.print_freq = int(print_freq)
        self.start_time = None

    def _on_training_start(self) -> None:
        self.start_time = time.time()
        print()
        print("Training started.")
        print(f"Run folder: {BASE_DIR.resolve()}")
        print(f"Device: {DEVICE}")
        print()

    def _on_step(self) -> bool:
        if self.n_calls % self.print_freq == 0:
            elapsed = time.time() - self.start_time if self.start_time else 0.0
            fps = int(self.num_timesteps / elapsed) if elapsed > 0 else 0
            print(f"[progress] steps={self.num_timesteps:,} elapsed={elapsed/3600:.2f} hr approx_fps={fps}")
        return True


def build_model(train_env):
    model = DQN(
        policy="CnnPolicy",
        env=train_env,
        learning_rate=LEARNING_RATE,
        buffer_size=BUFFER_SIZE,
        learning_starts=LEARNING_STARTS,
        batch_size=BATCH_SIZE,
        tau=1.0,
        gamma=GAMMA,
        train_freq=TRAIN_FREQ,
        gradient_steps=GRADIENT_STEPS,
        target_update_interval=TARGET_UPDATE_INTERVAL,
        exploration_fraction=EXPLORATION_FRACTION,
        exploration_initial_eps=EXPLORATION_INITIAL_EPS,
        exploration_final_eps=EXPLORATION_FINAL_EPS,
        optimize_memory_usage=False,
        tensorboard_log=str(TENSORBOARD_DIR),
        verbose=1,
        device=DEVICE,
    )
    return model


def train(resume: bool, total_timesteps: int) -> None:
    make_dirs()
    set_global_seeds(SEED)

    train_env = make_vec_env(seed=SEED, render_mode=None, monitor_dir=RESULTS_DIR / "monitor_train")
    eval_env = make_vec_env(seed=SEED + 10_000, render_mode=None, monitor_dir=RESULTS_DIR / "monitor_eval")

    if resume and FINAL_MODEL_PATH.exists():
        print(f"Resuming from: {FINAL_MODEL_PATH}")
        model = DQN.load(str(FINAL_MODEL_PATH), env=train_env, device=DEVICE)

        if FINAL_REPLAY_BUFFER_PATH.exists():
            print(f"Loading replay buffer: {FINAL_REPLAY_BUFFER_PATH}")
            model.load_replay_buffer(str(FINAL_REPLAY_BUFFER_PATH))
        else:
            print("No replay buffer found. Resuming without replay buffer.")
    else:
        if resume:
            print("Resume requested, but final model was not found. Starting from scratch.")
        model = build_model(train_env)

    checkpoint_callback = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ,
        save_path=str(CHECKPOINT_DIR),
        name_prefix="dqn_car_racing",
        save_replay_buffer=True,
        save_vecnormalize=True,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(BEST_MODEL_DIR),
        log_path=str(RESULTS_DIR / "eval_logs"),
        eval_freq=EVAL_FREQ,
        n_eval_episodes=N_EVAL_DURING_TRAINING,
        deterministic=True,
        render=False,
    )

    progress_callback = TimeAndPathCallback(print_freq=50_000)
    callbacks = [checkpoint_callback, eval_callback, progress_callback]

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            log_interval=10,
            reset_num_timesteps=not resume,
            progress_bar=False,
        )
    finally:
        print("Saving final model and replay buffer...")
        model.save(str(FINAL_MODEL_PATH))
        model.save_replay_buffer(str(FINAL_REPLAY_BUFFER_PATH))

        train_env.close()
        eval_env.close()

    print()
    print("Training complete.")
    print(f"Final model: {FINAL_MODEL_PATH.resolve()}")
    print(f"Replay buffer: {FINAL_REPLAY_BUFFER_PATH.resolve()}")
    print(f"Best model:  {BEST_MODEL_PATH.resolve()}")


def evaluate(model_path: Path, n_episodes: int = 100, seed: int = 12345) -> dict[str, Any]:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    eval_env = make_vec_env(seed=seed, render_mode=None, monitor_dir=RESULTS_DIR / "leaderboard_eval")
    model = DQN.load(str(model_path), env=eval_env, device=DEVICE)

    episode_rewards = []
    episode_lengths = []

    for ep in range(n_episodes):
        obs = eval_env.reset()
        done = np.array([False])
        total_reward = 0.0
        length = 0

        while not bool(done[0]):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = eval_env.step(action)
            total_reward += float(reward[0])
            length += 1

        episode_rewards.append(total_reward)
        episode_lengths.append(length)

        print(f"Eval episode {ep + 1:03d}/{n_episodes}: reward={total_reward:.2f}, length={length}")

    eval_env.close()

    rewards = np.array(episode_rewards, dtype=np.float64)
    lengths = np.array(episode_lengths, dtype=np.float64)

    results = {
        "model_path": str(model_path),
        "n_episodes": int(n_episodes),
        "mean_reward": float(rewards.mean()),
        "std_reward": float(rewards.std(ddof=0)),
        "min_reward": float(rewards.min()),
        "max_reward": float(rewards.max()),
        "mean_length": float(lengths.mean()),
        "std_length": float(lengths.std(ddof=0)),
        "rewards": [float(x) for x in episode_rewards],
        "lengths": [int(x) for x in episode_lengths],
        "action_repeat": ACTION_REPEAT,
        "frame_size": FRAME_SIZE,
        "frame_stack": FRAME_STACK,
        "seed": seed,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"leaderboard_eval_{n_episodes}_episodes.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print()
    print("Leaderboard-style evaluation complete.")
    print(f"Average return over {n_episodes} episodes: {results['mean_reward']:.2f} +/- {results['std_reward']:.2f}")
    print(f"Saved results to: {out_path.resolve()}")

    return results


def record_video(model_path: Path, seed: int = 54321, video_length: int = 1000) -> None:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    video_env = make_vec_env(seed=seed, render_mode="rgb_array", monitor_dir=RESULTS_DIR / "video_monitor")

    video_env = VecVideoRecorder(
        video_env,
        str(VIDEO_DIR),
        record_video_trigger=lambda step: step == 0,
        video_length=video_length,
        name_prefix="dqn_car_racing_local",
    )

    model = DQN.load(str(model_path), env=video_env, device=DEVICE)

    obs = video_env.reset()

    try:
        for _ in range(video_length):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = video_env.step(action)
            if bool(done[0]):
                break
    finally:
        video_env.close()

    print(f"Video saved in: {VIDEO_DIR.resolve()}")


def make_dirs() -> None:
    for d in [MODEL_DIR, CHECKPOINT_DIR, TENSORBOARD_DIR, VIDEO_DIR, RESULTS_DIR, BEST_MODEL_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def choose_model_path(prefer_best: bool = True) -> Path:
    if prefer_best and BEST_MODEL_PATH.exists():
        return BEST_MODEL_PATH
    if FINAL_MODEL_PATH.exists():
        return FINAL_MODEL_PATH
    raise FileNotFoundError(
        f"No model found. Expected either {BEST_MODEL_PATH} or {FINAL_MODEL_PATH}."
    )


def print_settings() -> None:
    print("=" * 70)
    print("CarRacing DQN local training")
    print("=" * 70)
    print(f"ENV_ID: {ENV_ID}")
    print(f"DEVICE: {DEVICE}")
    print(f"BASE_DIR: {BASE_DIR.resolve()}")
    print(f"TOTAL_TIMESTEPS default: {TOTAL_TIMESTEPS:,}")
    print(f"ACTION_REPEAT: {ACTION_REPEAT}")
    print(f"FRAME_SIZE: {FRAME_SIZE}")
    print(f"FRAME_STACK: {FRAME_STACK}")
    print(f"BUFFER_SIZE: {BUFFER_SIZE:,}")
    print(f"BATCH_SIZE: {BATCH_SIZE}")
    print(f"LEARNING_STARTS: {LEARNING_STARTS:,}")
    print(f"EXPLORATION_FRACTION: {EXPLORATION_FRACTION}")
    print(f"EXPLORATION_FINAL_EPS: {EXPLORATION_FINAL_EPS}")
    print("=" * 70)
    print()


def parse_args():
    parser = argparse.ArgumentParser(description="Train/evaluate DQN on Gymnasium CarRacing-v3 locally.")

    parser.add_argument(
        "--timesteps",
        type=int,
        default=TOTAL_TIMESTEPS,
        help="Number of timesteps to train for this run.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from final_model.zip if it exists.",
    )

    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and evaluate the saved model.",
    )

    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=N_EVAL_EPISODES,
        help="Number of evaluation episodes.",
    )

    parser.add_argument(
        "--video",
        action="store_true",
        help="Record one video from the saved model.",
    )

    parser.add_argument(
        "--final",
        action="store_true",
        help="Use final_model.zip instead of best_model.zip for eval/video.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    make_dirs()
    print_settings()

    if args.eval_only:
        model_path = FINAL_MODEL_PATH if args.final else choose_model_path(prefer_best=True)
        evaluate(model_path=model_path, n_episodes=args.eval_episodes)
        return

    if args.video:
        model_path = FINAL_MODEL_PATH if args.final else choose_model_path(prefer_best=True)
        record_video(model_path=model_path)
        return

    train(resume=args.resume, total_timesteps=args.timesteps)


if __name__ == "__main__":
    main()
