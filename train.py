"""
PPO training loop for the quadrotor position-tracking task, with TensorBoard
logging and periodic checkpointing.

Usage:
    python train.py --xml skydio_x2/scene.xml --timesteps 2000000

View logs:
    tensorboard --logdir ./logs
"""

import argparse
import os
from datetime import datetime

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor

from env import QuadEnv


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--xml", type=str, default="skydio_x2/scene.xml",
                    help="Path to the MJCF model file")
    p.add_argument("--timesteps", type=int, default=2_000_000,
                    help="Total training timesteps")
    p.add_argument("--n_envs", type=int, default=6,
                    help="Number of parallel environments. Rule of thumb: "
                         "leave 1-2 logical threads free for the main "
                         "training process and OS.")
    p.add_argument("--log_dir", type=str, default="./logs",
                    help="Root directory for TensorBoard logs and checkpoints")
    p.add_argument("--run_name", type=str, default=None,
                    help="Name for this run (defaults to timestamp)")
    p.add_argument("--checkpoint_freq", type=int, default=100_000,
                    help="Save a model checkpoint every N timesteps (per env, see note in code)")
    p.add_argument("--eval_freq", type=int, default=50_000,
                    help="Run evaluation every N timesteps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto",
                    choices=["auto", "cpu", "cuda"],
                    help="Torch device for the policy network. For small MLP "
                         "policies with CPU-bound MuJoCo stepping, 'cpu' is "
                         "often as fast or faster than 'cuda' — benchmark both.")
    p.add_argument("--torch_threads", type=int, default=2,
                    help="Threads PyTorch uses for its own CPU ops (the "
                         "policy network update). Keep this small on "
                         "low-core machines so it doesn't contend with the "
                         "env subprocesses for CPU time.")
    return p.parse_args()
 

def make_env_fn(xml_path):
    def _init():
        env = QuadEnv(xml_path=xml_path)
        return env
    return _init


def main():
    args = parse_args()

    run_name = args.run_name or datetime.now().strftime("ppo_quad_%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.log_dir, run_name)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    best_model_dir = os.path.join(run_dir, "best_model")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)

    # --- vectorized training env ---
    train_env = make_vec_env(
        make_env_fn(args.xml),
        n_envs=args.n_envs,
        seed=args.seed,
    )

    # --- separate eval env (single, wrapped in Monitor for episode stats) ---
    eval_env = Monitor(QuadEnv(xml_path=args.xml))

    # --- callbacks ---
    # save_freq is per-environment step count in SB3's VecEnv accounting,
    # so divide by n_envs to get checkpoints roughly every `checkpoint_freq`
    # total timesteps across all envs combined.
    checkpoint_callback = CheckpointCallback(
        save_freq=max(args.checkpoint_freq // args.n_envs, 1),
        save_path=ckpt_dir,
        name_prefix="ppo_quad",
        save_replay_buffer=False,
        save_vecnormalize=True,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=best_model_dir,
        log_path=run_dir,
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )

    # --- model ---
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        verbose=1,
        seed=args.seed,
        tensorboard_log=args.log_dir,
        n_steps=2048,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.5,
        ent_coef=0.0,
        learning_rate=3e-4,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
    )

    print(f"Starting training run '{run_name}' for {args.timesteps} timesteps")
    print(f"TensorBoard logs: {args.log_dir} (run this: tensorboard --logdir {args.log_dir})")

    model.learn(
        total_timesteps=args.timesteps,
        tb_log_name=run_name,
        callback=[checkpoint_callback, eval_callback],
        progress_bar=True,
    )

    final_model_path = os.path.join(run_dir, "final_model")
    model.save(final_model_path)
    print(f"Training complete. Final model saved to {final_model_path}.zip")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()