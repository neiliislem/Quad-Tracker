# Quadrotor MuJoCo Simulation

A MuJoCo quadrotor simulation project with keyboard teleoperation and a
reinforcement-learning environment for PPO-based position tracking. The
simulation uses the Skydio X2 MJCF model.

![Skydio X2 model preview](skydio_x2/x2.png)

## Features

- Load and inspect the quadrotor model in the MuJoCo viewer.
- Fly the model manually with keyboard controls.
- Train a stabilized PPO policy with `VecNormalize`, distance curriculum, first-order motor lag, and disturbance randomization.
- Evaluate saved policies quantitatively on a fixed-seed physical-metrics benchmark (`eval_policy.py`).
- Watch a saved policy track static or continuously moving targets (`--target_vel`) in the interactive MuJoCo viewer.

## Project layout

```text
.
├── env.py                    # Gymnasium quadrotor environment (50 Hz, hover-centered, motor lag)
├── eval_policy.py            # Fixed-seed physical-metrics policy evaluator
├── main.py                   # Interactive keyboard teleoperation
├── play_model.py             # Run a saved PPO policy in the viewer (static or moving target)
├── teleop.py                 # Pygame keyboard controls
├── train.py                  # Stabilized PPO training with VecNormalize & curriculum
├── view.py                   # Open the model in the MuJoCo viewer
├── requirements.txt
├── results/
│   ├── evaluation_summary.csv
│   ├── stage_comparison.csv
│   └── training_returns.png
└── skydio_x2/                # MJCF model and required assets
```

Training checkpoints, TensorBoard events, and local environment files are
excluded from Git. The compact evaluation summary and chart in `results/` are
kept as the project showcase.

## Setup

Use Python 3.10 or newer. From the project root, create and activate a virtual
environment in PowerShell, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the simulation

Open the model in the MuJoCo viewer:

```powershell
python view.py
```

Start keyboard teleoperation:

```powershell
python main.py
```

Focus the Pygame teleoperation window to use the controls:

| Motor | Decrease | Increase |
|---|---|---|
| 1 | `A` | `Z` |
| 2 | `Q` | `S` |
| 3 | `E` | `R` |
| 4 | `D` | `F` |

## Train and evaluate a policy

Start a PPO training run (1,000,000 timesteps takes ~7 minutes on a 6-core CPU):

```powershell
python train.py --xml skydio_x2/scene.xml --timesteps 1000000 --run_name stage3_1M_tuned
```

Training runs, checkpoints, and `vecnormalize.pkl` statistics are written under `logs/` (ignored by Git).
Monitor training with TensorBoard in another terminal:

```powershell
tensorboard --logdir .\logs
```

After training, run a saved model in the interactive viewer (`vecnormalize.pkl` is auto-loaded from the same directory):

```powershell
python play_model.py --model logs/stage3_1M_tuned/final_model.zip --realtime
```

Track a target moving continuously along a direction (`VX VY VZ` in m/s):

```powershell
python play_model.py --model logs/stage3_1M_tuned/final_model.zip --realtime --target_vel 0.5 0 0
```

Run the standardized 20-episode physical-metrics benchmark (optionally with `--perturb` for randomized initial pose/velocity or `--target_vel` for moving targets):

```powershell
python eval_policy.py --model logs/stage3_1M_tuned/final_model.zip --vecnorm logs/stage3_1M_tuned/vecnormalize.pkl
```

The playback script also accepts `--episodes`, `--device`, `--speed`, `--seed`, and `--target_vel`;
run `python play_model.py --help` for all options.

## Policy stabilization & tracking improvements

To eliminate PPO policy collapses and improve steady-state tracking accuracy, the environment and training pipeline were upgraded in three incremental stages:

1. **Action-space & PPO stabilization (`env.py`, `train.py`, `play_model.py`):**
   - Centered motor actions around hover thrust (`action = 0 → 3.25 N/motor`) instead of 2× gravity.
   - Fixed `prev_action` and step-counter ordering in `QuadEnv.step()`.
   - Added `VecNormalize` (observations and rewards) with automatic `vecnormalize.pkl` saving/loading.
   - Tuned PPO (`clip_range=0.2`, `target_kl=0.02`, `batch_size=512`, `n_epochs=5`, linear LR decay `3e-4 → 1e-5`, `SubprocVecEnv`, 20-episode eval).
2. **Smooth multi-scale reward, horizon & altitude awareness (`env.py`):**
   - Replaced the negative linear distance penalty (which created an early-crash local optimum beyond 1.5 m) with bounded positive multi-scale distance shaping (`exp(-0.5d) + exp(-2.5d) + exp(-6.0d)`), dense progress reward, near-target velocity damping (`exp(-5.0d)`), yaw-rate damping, and a `-20` termination penalty.
   - Added altitude `pos[2]` to observations (`obs_dim = 23`) and switched to 50 Hz control (`sim_dt = 0.02`, `max_episode_steps = 500`) to double the effective discount horizon.
3. **Motor dynamics, robustness & curriculum (`env.py`, `train.py`):**
   - Added first-order motor lag (`motor_tau = 0.02 s`), randomized initial pose/velocity (`z ∈ [1.0, 2.0] m`, `±10°` tilt, `±180°` yaw, `±0.3 m/s` & `±0.3 rad/s`), `log_std_init = -0.5`, a 3-stage target-range curriculum (`1.5 m → 2.2 m → 3.0 m`), and continuous moving-target support (`--target_vel`).

### Standardized 20-episode benchmark (full 3 m target range)

Recorded in [results/stage_comparison.csv](results/stage_comparison.csv) across 20 fixed seeds (`1000–1019`):

| Model | Timesteps | Survival | Final err (mean / med) | Mean pos err | Time < 25 cm | Mean tilt | Action diff |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_2M_best` | 1,849,926 | 35.0% | 2.032 / 2.303 m | 2.138 m | 23.8% | 21.8° | 0.1954 |
| `baseline_3M_best` | 2,599,896 | 10.0% | 2.063 / 1.953 m | 2.376 m | 8.2% | 26.6° | 0.1117 |
| `stage2_best` | 300,000 | 100.0% | 0.250 / 0.252 m | 0.769 m | 19.0% | 1.4° | 0.0079 |
| `stage3_best` | 300,000 | 100.0% | 0.236 / 0.221 m | 0.851 m | 21.1% | 1.1° | 0.0036 |
| `stage3_1M_tuned_final` | 1,000,000 | 100.0% | **0.029 / 0.028 m** | **0.458 m** | **70.8%** | 1.2° | 0.0114 |
| `stage3_1M_tuned_best_perturbed` | 1,000,000 | 100.0% | **0.026 / 0.025 m** | **0.437 m** | **70.4%** | 1.3° | 0.0138 |

## Baseline evaluation showcase (original runs)

The chart below summarizes the saved five-episode evaluation snapshots from
three existing training runs. Each point is the mean episode reward at that
timestep; the shaded area is one standard deviation across the five episodes.
Rewards are noisy and should be read as recorded evaluations, not as a
guarantee of performance.

![PPO evaluation reward curves](results/training_returns.png)

| Run | Evaluated timesteps | Initial mean reward | Best mean reward | Final mean reward |
|---|---:|---:|---:|---:|
| `ppo_quad_20260924_140240` | 1,999,920 | -53.21 | 720.59 at 1,849,926 | 677.99 |
| `ppo_quad_20260925_144216` | 149,994 | -102.47 | -93.32 at 99,996 | -100.96 |
| `ppo_quad_20260925_144623` | 2,999,880 | -107.72 | 1,042.71 at 2,599,896 | 311.62 |

The underlying per-evaluation means and standard deviations are in
[results/evaluation_summary.csv](results/evaluation_summary.csv). Each
evaluation consists of five episodes; the short second run is included for
completeness and is not directly comparable to the longer runs.

## Model attribution and licensing

The Skydio X2 model directory includes its own README, changelog, and
Apache-2.0 license. Review that license and the terms for all project
dependencies and assets before redistribution. No license is specified here
for the project code.
