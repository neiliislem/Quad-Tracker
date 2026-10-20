"""
Load a trained PPO model and watch it fly in the MuJoCo viewer.

Usage:
    python play_model.py --model logs/ppo_quad_20260924_101500/best_model/best_model.zip
    python play_model.py --model logs/ppo_quad_20260924_101500/final_model.zip --episodes 5
    python play.py --model path/to/model.zip --deterministic false   # sample stochastic actions
"""

import argparse
import time

import numpy as np
import mujoco.viewer
from stable_baselines3 import PPO

from env import QuadEnv


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True,
                    help="Path to a saved SB3 model .zip file")
    p.add_argument("--xml", type=str, default="skydio_x2/scene.xml",
                    help="Path to the MJCF model file (must match what the model was trained on)")
    p.add_argument("--episodes", type=int, default=10,
                    help="Number of episodes to run")
    p.add_argument("--deterministic", type=lambda s: s.lower() != "false", default=True,
                    help="Use deterministic (mean) actions instead of sampling from the policy")
    p.add_argument("--seed", type=int, default=None,
                    help="Seed for reproducible rollouts (default: random each run)")
    p.add_argument("--realtime", action="store_true",
                    help="Sleep between steps to roughly match wall-clock sim time "
                         "(otherwise runs as fast as rendering allows)")
    p.add_argument("--speed", type=float, default=1.0,
                    help="Playback speed multiplier, only applies with --realtime. "
                         "0.25 = quarter speed (slow motion), 2.0 = double speed.")
    p.add_argument("--device", type=str, default="cpu",
                    help="Device to run inference on (cpu is fine and usually faster for play)")
    return p.parse_args()

def show_marker(viewer, pos, idx=0, radius=0.02, rgba=(1, 0, 0, 1)):
    """Draw/update a sphere marker at pos=(x, y, z) in world coordinates.
    idx: marker slot, so you can display several markers at once."""
    scn = viewer.user_scn
    mujoco.mjv_initGeom(
        scn.geoms[idx],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[radius, 0, 0],
        pos=np.asarray(pos, dtype=np.float64),
        mat=np.eye(3).flatten(),
        rgba=np.asarray(rgba, dtype=np.float32),
    )
    scn.ngeom = max(scn.ngeom, idx + 1)



def main():
    args = parse_args()

    env = QuadEnv(xml_path=args.xml)
    model = PPO.load(args.model, device=args.device)

    print(f"Loaded model from {args.model}")
    print(f"Running {args.episodes} episode(s), deterministic={args.deterministic}")

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        for ep in range(args.episodes):
            obs, info = env.reset(seed=args.seed)
            target = info["target_pos"]
            print(f"\nEpisode {ep + 1}/{args.episodes} | target = "
                  f"[{target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f}]")

            ep_reward = 0.0
            ep_len = 0
            terminated = truncated = False

            while not (terminated or truncated):
                if not viewer.is_running():
                    print("Viewer closed, exiting.")
                    env.close()
                    return

                action, _states = model.predict(obs, deterministic=args.deterministic)
                obs, reward, terminated, truncated, info = env.step(action)

                ep_reward += reward
                ep_len += 1
                show_marker(viewer,target)


                viewer.sync()
                if args.realtime:
                    time.sleep(env.sim_dt)

            reason = "crashed/flew away/flipped" if terminated else "time limit reached"
            print(f"  episode reward: {ep_reward:.2f} | length: {ep_len} steps | "
                  f"ended: {reason} | final pos error: {info['pos_error_norm']:.3f} m")

    env.close()


if __name__ == "__main__":
    main()