# Quadrotor MuJoCo Simulation

A MuJoCo quadrotor simulation project with keyboard teleoperation and a
reinforcement-learning environment for PPO-based position tracking. The
simulation uses the Skydio X2 MJCF model.

![Skydio X2 model preview](skydio_x2/x2.png)

## Features

- Load and inspect the quadrotor model in the MuJoCo viewer.
- Fly the model manually with keyboard controls.
- Train a PPO policy to reach randomly sampled target positions.
- Evaluate a saved policy in the interactive MuJoCo viewer.

## Project layout

```text
.
├── env.py                    # Gymnasium quadrotor environment
├── main.py                   # Interactive keyboard teleoperation
├── play_model.py             # Run a saved PPO policy in the viewer
├── teleop.py                 # Pygame keyboard controls
├── train.py                  # PPO training and evaluation
├── view.py                   # Open the model in the MuJoCo viewer
├── requirements.txt
├── results/
│   ├── evaluation_summary.csv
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

Start a PPO training run:

```powershell
python train.py --xml skydio_x2/scene.xml --timesteps 2000000
```

Training runs and checkpoints are written under `logs/` (ignored by Git).
Monitor training with TensorBoard in another terminal:

```powershell
tensorboard --logdir .\logs
```

After training, run a saved model in the interactive viewer. Replace the run
directory with the one created by your training command:

```powershell
python play_model.py --model logs/ppo_quad_<run>/best_model/best_model.zip
```

The playback script also accepts `--episodes`, `--device`, and `--realtime`;
run `python play_model.py --help` for all options.

## Evaluation showcase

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
