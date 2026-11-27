"""
PPO training loop for the quadrotor position-tracking task, with TensorBoard
logging, VecNormalize statistics tracking, and periodic checkpointing.

Usage:
    python train.py --xml skydio_x2/scene.xml --timesteps 500000

View logs:
    tensorboard --logdir ./logs
"""

import argparse
import os
from datetime import datetime

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from env import QuadEnv


def linear_schedule(initial_lr: float, final_lr: float = 1e-5):
    def _schedule(progress_remaining: float) -> float:
        return final_lr + progress_remaining * (initial_lr - final_lr)
    return _schedule


class SaveVecNormalizeCallback(BaseCallback):
    """Saves VecNormalize running stats whenever EvalCallback finds a new best model."""

    def __init__(self, save_path: str, verbose: int = 0):
        super().__init__(verbose)
        self.save_path = save_path

    def _on_step(self) -> bool:
        vec_env = self.model.get_vec_normalize_env()
        if vec_env is not None:
            vec_env.save(self.save_path)
        return True


class TargetRangeCurriculumCallback(BaseCallback):
    """Expands target_sampling_range in stages over training progress."""

    def __init__(self, total_timesteps: int, stages=((0.0, 1.0), (0.20, 2.0), (0.45, 3.0)), verbose: int = 1):
        super().__init__(verbose)
        self.total_timesteps = max(1, total_timesteps)
        self.stages = sorted(stages, key=lambda x: x[0])
        self._current_range = None

    def _on_step(self) -> bool:
        progress = self.num_timesteps / self.total_timesteps
        target_range = self.stages[0][1]
        for frac, rng in self.stages:
            if progress >= frac:
                target_range = rng
        if target_range != self._current_range:
            self.training_env.env_method("set_target_sampling_range", target_range)
            self._current_range = target_range
            if self.verbose:
                print(f"[Curriculum] step={self.num_timesteps}: target_sampling_range -> {target_range:.1f} m")
        return True


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--xml", type=str, default="skydio_x2/scene.xml",
                    help="Path to the MJCF model file")
    p.add_argument("--timesteps", type=int, default=2_000_000,
                    help="Total training timesteps")
    p.add_argument("--n_envs", type=int, default=6,
                    help="Number of parallel environments.")
    p.add_argument("--log_dir", type=str, default="./logs",
                    help="Root directory for TensorBoard logs and checkpoints")
    p.add_argument("--run_name", type=str, default=None,
                    help="Name for this run (defaults to timestamp)")
    p.add_argument("--checkpoint_freq", type=int, default=100_000,
                    help="Save a model checkpoint every N total timesteps")
    p.add_argument("--eval_freq", type=int, default=50_000,
                    help="Run evaluation every N total timesteps")
    p.add_argument("--n_eval_episodes", type=int, default=20,
                    help="Number of episodes per evaluation")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu",
                    choices=["auto", "cpu", "cuda"],
                    help="Torch device for the policy network.")
    p.add_argument("--torch_threads", type=int, default=2,
                    help="Threads PyTorch uses for CPU ops.")
    p.add_argument("--no_progress", action="store_true",
                    help="Disable progress bar (cleaner for non-interactive logs)")
    return p.parse_args()


def make_env_fn(xml_path, target_sampling_range=3.0, init_perturb=False):
    def _init():
        return QuadEnv(
            xml_path=xml_path,
            target_sampling_range=target_sampling_range,
            init_perturb=init_perturb,
        )
    return _init


def main():
    args = parse_args()
    torch.set_num_threads(args.torch_threads)

    run_name = args.run_name or datetime.now().strftime("ppo_quad_%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.log_dir, run_name)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    best_model_dir = os.path.join(run_dir, "best_model")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)

    # --- vectorized training env with VecNormalize + initial perturbations ---
    vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    train_env = make_vec_env(
        make_env_fn(args.xml, target_sampling_range=1.5, init_perturb=True),
        n_envs=args.n_envs,
        seed=args.seed,
        vec_env_cls=vec_cls,
    )
    train_env = VecNormalize(
        train_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
    )

    # --- separate eval env at full target range (stats synced by EvalCallback) ---
    eval_env = make_vec_env(
        make_env_fn(args.xml, target_sampling_range=3.0, init_perturb=False),
        n_envs=1,
        seed=args.seed + 10_000,
        vec_env_cls=DummyVecEnv,
    )
    eval_env = VecNormalize(
        eval_env,
        training=False,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
    )

    # --- callbacks ---
    checkpoint_callback = CheckpointCallback(
        save_freq=max(args.checkpoint_freq // args.n_envs, 1),
        save_path=ckpt_dir,
        name_prefix="ppo_quad",
        save_replay_buffer=False,
        save_vecnormalize=True,
    )

    save_best_vecnorm = SaveVecNormalizeCallback(
        save_path=os.path.join(best_model_dir, "vecnormalize.pkl")
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=best_model_dir,
        callback_on_new_best=save_best_vecnorm,
        log_path=run_dir,
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=args.n_eval_episodes,
        deterministic=True,
        render=False,
    )

    curriculum_callback = TargetRangeCurriculumCallback(
        total_timesteps=args.timesteps,
        stages=((0.0, 1.5), (0.10, 2.2), (0.25, 3.0)),
    )

    # --- model ---
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        verbose=1,
        seed=args.seed,
        device=args.device,
        tensorboard_log=args.log_dir,
        n_steps=1024,
        batch_size=512,
        n_epochs=5,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        target_kl=0.02,
        ent_coef=0.0,
        learning_rate=linear_schedule(3e-4, 1e-5),
        policy_kwargs=dict(log_std_init=-0.5, net_arch=dict(pi=[256, 256], vf=[256, 256])),
    )

    print(f"Starting training run '{run_name}' for {args.timesteps} timesteps (device={args.device}, n_envs={args.n_envs})")

    model.learn(
        total_timesteps=args.timesteps,
        tb_log_name=run_name,
        callback=[checkpoint_callback, eval_callback, curriculum_callback],
        progress_bar=not args.no_progress,
    )

    final_model_path = os.path.join(run_dir, "final_model")
    model.save(final_model_path)
    train_env.save(os.path.join(run_dir, "vecnormalize.pkl"))
    print(f"Training complete. Final model saved to {final_model_path}.zip")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
