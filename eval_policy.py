"""
Standardized physical-metrics evaluator for quadrotor tracking policies.
Runs N fixed-seed episodes at full target_sampling_range=3.0 and records
reward-independent tracking metrics so different stages/rewards are directly comparable.
"""

import argparse
import csv
import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env import QuadEnv


def evaluate(
    model_path: str,
    xml_path: str = "skydio_x2/scene.xml",
    vecnorm_path: str | None = None,
    n_episodes: int = 20,
    base_seed: int = 1000,
    label: str = "run",
    csv_path: str | None = "results/stage_comparison.csv",
    timesteps: int = 0,
    init_perturb: bool = False,
    target_velocity: tuple[float, float, float] | None = None,
):
    raw_env = QuadEnv(
        xml_path=xml_path,
        target_sampling_range=3.0,
        init_perturb=init_perturb,
        target_velocity=target_velocity,
    )

    vec_norm = None
    if vecnorm_path and os.path.exists(vecnorm_path):
        dummy = DummyVecEnv([lambda: QuadEnv(xml_path=xml_path, target_sampling_range=3.0, init_perturb=init_perturb)])
        vec_norm = VecNormalize.load(vecnorm_path, dummy)
        vec_norm.training = False
        vec_norm.norm_reward = False

    model = PPO.load(model_path, device="cpu")

    ep_rewards = []
    ep_lengths = []
    survived = []
    final_errors = []
    mean_errors = []
    pct_within_25cm = []
    mean_tilts_deg = []
    action_rms_diffs = []

    for ep in range(n_episodes):
        obs, info = raw_env.reset(seed=base_seed + ep)
        terminated = truncated = False
        ep_rew = 0.0
        steps = 0
        errors = []
        tilts = []
        act_diffs = []
        last_action = None

        while not (terminated or truncated):
            obs_in = vec_norm.normalize_obs(obs) if vec_norm is not None else obs
            action, _ = model.predict(obs_in, deterministic=True)
            obs, reward, terminated, truncated, info = raw_env.step(action)

            ep_rew += float(reward)
            steps += 1
            errors.append(float(info["pos_error_norm"]))

            R = raw_env._get_rotation_matrix()
            tilt_deg = float(np.rad2deg(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))
            tilts.append(tilt_deg)

            if last_action is not None:
                act_diffs.append(float(np.linalg.norm(action - last_action)))
            last_action = np.asarray(action, dtype=np.float32).copy()

        ep_rewards.append(ep_rew)
        ep_lengths.append(steps)
        survived.append(0.0 if terminated else 1.0)
        final_errors.append(errors[-1])
        mean_errors.append(float(np.mean(errors)))
        pct_within_25cm.append(100.0 * float(np.mean([e < 0.25 for e in errors])))
        mean_tilts_deg.append(float(np.mean(tilts)))
        action_rms_diffs.append(float(np.mean(act_diffs)) if act_diffs else 0.0)

    raw_env.close()
    if vec_norm is not None:
        vec_norm.close()

    metrics = {
        "stage": label,
        "timesteps": timesteps,
        "episodes": n_episodes,
        "survival_rate_pct": round(100.0 * float(np.mean(survived)), 1),
        "mean_ep_len": round(float(np.mean(ep_lengths)), 1),
        "mean_final_err_m": round(float(np.mean(final_errors)), 3),
        "median_final_err_m": round(float(np.median(final_errors)), 3),
        "mean_pos_err_m": round(float(np.mean(mean_errors)), 3),
        "pct_time_within_25cm": round(float(np.mean(pct_within_25cm)), 1),
        "mean_tilt_deg": round(float(np.mean(mean_tilts_deg)), 1),
        "action_smoothness_diff": round(float(np.mean(action_rms_diffs)), 4),
        "mean_reward": round(float(np.mean(ep_rewards)), 2),
        "std_reward": round(float(np.std(ep_rewards)), 2),
    }

    print(f"\n=== Evaluation: {label} ({n_episodes} fixed episodes) ===")
    for k, v in metrics.items():
        if k != "stage":
            print(f"  {k}: {v}")

    if csv_path:
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(metrics)

    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--xml", type=str, default="skydio_x2/scene.xml")
    p.add_argument("--vecnorm", type=str, default=None)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--label", type=str, default="run")
    p.add_argument("--timesteps", type=int, default=0)
    p.add_argument("--csv", type=str, default="results/stage_comparison.csv")
    p.add_argument("--perturb", action="store_true", help="Evaluate with randomized initial pose & velocity")
    p.add_argument("--target_vel", type=float, nargs=3, default=None, metavar=("VX", "VY", "VZ"),
                   help="Constant target velocity (m/s) for moving-target evaluation")
    args = p.parse_args()

    evaluate(
        model_path=args.model,
        xml_path=args.xml,
        vecnorm_path=args.vecnorm,
        n_episodes=args.episodes,
        base_seed=args.seed,
        label=args.label,
        csv_path=args.csv,
        timesteps=args.timesteps,
        init_perturb=args.perturb,
        target_velocity=args.target_vel,
    )


if __name__ == "__main__":
    main()
