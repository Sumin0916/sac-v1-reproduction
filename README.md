# SAC-v1 Reproduction on Gymnasium MuJoCo

PyTorch reproduction of the original **Soft Actor-Critic (SAC-v1)** algorithm
from Haarnoja et al., *Soft Actor-Critic: Off-Policy Maximum Entropy Deep
Reinforcement Learning with a Stochastic Actor* ([paper](https://arxiv.org/abs/1801.01290),
[official implementation](https://github.com/haarnoja/sac)).

This project implements the 2018 formulation with a separate value network,
double Q-functions, a tanh-Gaussian policy, and fixed reward scaling. It does
**not** use the later automatic entropy-temperature formulation commonly called
SAC-v2.

> **Scope:** This is not a full statistical reproduction of the original
> benchmark. It is a limited, implementation-level sanity check showing that
> SAC-v1 learns meaningful policies and broadly follows the learning trends in
> the paper under a modern Gymnasium/MuJoCo setup.

## Results

Three seeds were trained to the same per-environment step budget. The blue
curves show the 3-seed moving mean over approximately 21k environment steps;
the blue region is the min-max range. Orange curves and regions are recovered
directly from the vector paths in the official arXiv v2 Figure 1 PDFs.

![Three-seed learning curves](docs/assets/learning_curves.png)

| Environment | Steps per seed | Seeds | Moving-mean ratio at final step | Curve NRMSE |
|---|---:|---:|---:|---:|
| Hopper-v5 | 399,694 | 3 | 89.7% | 0.183 |
| Walker2d-v5 | 428,679 | 3 | 122.5% | 0.133 |
| HalfCheetah-v5 | 515,704 | 3 | 101.8% | 0.018 |
| Ant-v5 | 394,727 | 3 | 106.0% | 0.110 |
| Humanoid-v5 | 449,181 | 3 | 105.2% | 0.104 |

The ratio and NRMSE compare Gymnasium-v5 runs against the paper's Gym-v1
curve at matched steps. They are descriptive diagnostics, not claims of
statistical equivalence.

## Final-policy demos

The previews below use the final checkpoint from seed 2 and deterministic mean
actions. Full MP4s and checkpoints are generated locally and intentionally not
committed to keep the repository small.

| Hopper-v5 | Walker2d-v5 |
|---|---|
| ![Hopper](docs/assets/demos/hopper.gif) | ![Walker2d](docs/assets/demos/walker2d.gif) |

| HalfCheetah-v5 | Ant-v5 |
|---|---|
| ![HalfCheetah](docs/assets/demos/halfcheetah.gif) | ![Ant](docs/assets/demos/ant.gif) |

| Humanoid-v5 |
|---|
| ![Humanoid](docs/assets/demos/humanoid.gif) |

## Implementation

- Stochastic tanh-Gaussian actor
- Two Q-functions to reduce positive value bias
- Separate value and target-value networks, as in SAC-v1
- Fixed environment-specific reward scaling
- One gradient update per environment step
- Deterministic mean-action evaluation every 1,000 steps
- Checkpoint, plotting, and video-generation utilities

Main hyperparameters follow Appendix D of the paper:

| Parameter | Value |
|---|---:|
| Optimizer | Adam |
| Learning rate | `3e-4` |
| Discount | `0.99` |
| Target smoothing | `0.005` |
| Replay capacity | `1,000,000` |
| Batch size | `256` |
| Hidden layers | `2 x 256`, ReLU |
| Reward scale | `5` for Hopper/Walker2d/HalfCheetah/Ant; `20` for Humanoid |

## Setup

The experiments were run on Windows with an RTX 3060 Ti. Python 3.10 is
recommended.

```powershell
conda create -n sac-v1 python=3.10 -y
conda activate sac-v1
pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch build appropriate for the local driver if the
default package is not CUDA-enabled.

## Usage

Train one environment:

```powershell
python train.py --env Hopper-v5 --steps 400000 --seed 0 --device cpu --torch-threads 4
```

Run the original five-hour resource allocation for seed 0:

```powershell
python run_five_hour_budget.py --total-hours 5 --steps 1000000 --seed 0
```

Match a new seed to the exact per-environment steps reached by seed 0, then
regenerate plots and record every checkpoint:

```powershell
python run_matched_seed.py --seed 1 --match-seed 0
python run_matched_seed.py --seed 2 --match-seed 0 --record-videos --video-workers 2
```

Regenerate the paper comparison:

```powershell
python plot_results.py --run-root runs/five_hour_reproduction --reference paper-vector --smooth-window 21
```

Evaluate one checkpoint or create an MP4:

```powershell
python evaluate.py path/to/checkpoint.pt --episodes 1 --video
python record_seed_videos.py --run-root runs/five_hour_reproduction --seed 2 --workers 2
```

## Reference data

The official repository's downloadable benchmark archive was inspected, but it
uses Gym-v2 with `target_entropy=auto` and `reward_scale=1.0`. It is therefore
a different experiment from the fixed-temperature Gym-v1 curves in Figure 1.

For the default comparison, the SAC mean and five-seed min-max paths were
extracted from the standalone vector PDFs included in the official
`1801.01290v2` arXiv source. The resulting source-backed CSVs and SHA-256
manifests are stored under `reference/`.

## Limitations

| Paper | This reproduction |
|---|---|
| OpenAI Gym `*-v1` | Gymnasium `*-v5` |
| MuJoCo 1.31-era physics | MuJoCo 3.10 |
| TensorFlow implementation | PyTorch implementation |
| 5 seeds | 3 seeds |
| Up to 1M/3M/10M steps | Approximately 0.39M-0.52M steps |
| Includes Humanoid (rllab) | Gym environments only |

Simulator physics, observations, termination rules, seed count, and training
horizons differ. The results demonstrate implementation plausibility and
learning behavior, not bitwise or score-identical reproduction.

## Repository layout

```text
sac.py                     SAC-v1 update equations
networks.py                policy, Q, and value networks
replay_buffer.py           off-policy replay storage
train.py                   single-environment training
run_matched_seed.py        matched-step multi-environment experiment
plot_results.py            3-seed and paper-vector comparison
evaluate.py                deterministic checkpoint evaluation
record_seed_videos.py      batch checkpoint video generation
reference/                 source-backed comparison CSVs and manifests
docs/assets/               lightweight result figures and GIF previews
```

See [`IMPLEMENTATION_AUDIT.md`](IMPLEMENTATION_AUDIT.md) for the equation- and
hyperparameter-level audit against the paper.
