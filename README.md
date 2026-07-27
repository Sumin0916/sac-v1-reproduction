# SAC-v1 Figure 1 reproduction

Minimal PyTorch implementation of the original 2018 Soft Actor-Critic
formulation from [Haarnoja et al.](https://arxiv.org/abs/1801.01290). It keeps
the separate value network, twin Q-functions, tanh-Gaussian policy, fixed reward
scaling, and one update per environment step used by SAC-v1.

## Figure 1

Orange is the paper's five-seed mean and min-max envelope. Blue is this
three-seed reproduction: a centered 21-evaluation rolling mean with the
min-max envelope across seeds. Every reproduction run reaches 1M environment
steps.

![Six-benchmark Figure 1](figure1/figure1.png)

| Benchmark | Raw 3-seed final mean | Paper at 1M |
|---|---:|---:|
| Hopper | 3394.94 | 3313.06 |
| Walker2d | 4309.87 | 3722.95 |
| HalfCheetah | 11806.20 | 10387.49 |
| Ant | 3454.73 | 3604.29 |
| Humanoid (Gym) | 5491.61 | 5045.47 |
| Humanoid (rllab, 21 DoF) | 233.43 | 199.40 |

The first five benchmarks use Gymnasium-v5/MuJoCo 3.10 rather than the paper's
Gym-v1/MuJoCo 1.31. Their original 0.39M-0.52M checkpoints lacked replay,
environment, and RNG state, so the extension to 1M restored model/optimizer
state and refilled a fresh replay buffer for 10k steps before updates resumed.
This is a documented warm-start, not a bitwise uninterrupted continuation.
Ant seed 0 collapsed at the endpoint; it remains included in the mean and blue
range.

## Early vs. 1M videos

Each video compares the same training seed and reset seed. Early checkpoints
were chosen to show a clear performance difference while lasting at least 100
steps. HalfCheetah uses 0.1M because its 0.4M policy was already strong.

| Benchmark | Early return | 1M return | Video |
|---|---:|---:|---|
| Hopper, 0.1M vs. 1M | 318.51 | 3435.09 | [MP4](figure1/videos/hopper.mp4) |
| Walker2d, 0.1M vs. 1M | 560.31 | 4488.12 | [MP4](figure1/videos/walker2d.mp4) |
| HalfCheetah, 0.1M vs. 1M | 4558.01 | 12073.77 | [MP4](figure1/videos/halfcheetah.mp4) |
| Ant, 0.1M vs. 1M | 748.29 | 5710.11 | [MP4](figure1/videos/ant.mp4) |
| Humanoid (Gym), 0.2M vs. 1M | 516.16 | 5694.67 | [MP4](figure1/videos/humanoid-gym.mp4) |
| Humanoid (rllab), 0.1M vs. 1M | 44.39 | 236.90 | [MP4](figure1/videos/humanoid-rllab.mp4) |

The vector figure is also available as
[`figure1/figure1.pdf`](figure1/figure1.pdf), and exact endpoint values are in
[`figure1/results.csv`](figure1/results.csv).

## Run

```powershell
pip install -r requirements.txt
python train.py --env Hopper-v5 --steps 1000000 --seed 0
python train.py --env Humanoid-rllab --steps 1000000 --seed 0 --device cuda
```

Available environments are `Hopper-v5`, `Walker2d-v5`, `HalfCheetah-v5`,
`Ant-v5`, `Humanoid-v5`, and `Humanoid-rllab`.

## Files

```text
networks.py              policy, Q, and value networks
sac.py                   SAC-v1 update equations
replay_buffer.py         replay storage
experiment_config.py     paper hyperparameters and reward scales
experiment_utils.py      environment, evaluation, and checkpoint helpers
train.py                 common six-benchmark trainer
rllab_humanoid.py        MuJoCo 3.x port of the 21-DoF rllab Humanoid
assets/                  rllab MuJoCo model
figure1/                 final figure, endpoint CSV, and six comparison videos
```
