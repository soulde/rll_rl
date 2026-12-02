# RLL-RL

**RLL-RL** is a GPU-accelerated, lightweight learning library for robotics research. Its compact design allows
researchers to prototype and test new ideas without the overhead of modifying large, complex libraries. It supports
multi-GPU training and includes on-policy, off-policy, and teacher-student methods.

## Key Features

- **Minimal, readable codebase** with clear extension points for rapid prototyping.
- **Multiple on- and off-policy methods:** PPO, AMP, DistillationPPO, FastSAC, and TD-MPC2.
- **Teacher-student training:** Distillation plus DAgger data aggregation through dedicated runners.
- **High-throughput training** with native Multi-GPU support.
- **Proven performance** in numerous research publications.

## Learning Environments

Related robot learning libraries include:

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) (built on top of NVIDIA Isaac Sim)
- [Legged Gym](https://github.com/leggedrobotics/legged_gym) (built on top of NVIDIA Isaac Gym)
- [mjlab](https://github.com/mujocolab/mjlab) (built on top of MuJoCo Warp)
- [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) (built on top of MuJoCo MJX and Warp)

## Installation

Before installing RLL-RL, ensure that Python `3.9+` is available. It is recommended to install the library in a virtual
environment (e.g. using `venv` or `conda`), which is often already created by the used environment library (e.g.
Isaac Lab). If so, make sure to activate it before installing RLL-RL.

### Installing RLL-RL as a dependency

```bash
pip install git+https://github.com/soulde/rll_rl.git@v0.1.0
```

### Installing RLL-RL for development

```bash
git clone https://github.com/soulde/rll_rl
cd rll_rl
pip install -e .
```

### AMP reference-state initialization

AMP uses `algorithm.motion_dir` for expert transitions. With
`algorithm.reference_state_initialization: true`, an optional
`algorithm.rsi_motion_dir` can point to a separate directory of reset-state NPZ files. RSI samples
frames from this directory independently; clips may contain a single frame and do not contribute
expert transitions. If `rsi_motion_dir` is omitted, RSI continues to sample from `motion_dir`.

## Citation

This project builds on the research described in the original [RSL-RL paper](https://arxiv.org/abs/2509.10771):

```text
@article{schwarke2025rslrl,
  title={RSL-RL: A Learning Library for Robotics Research},
  author={Schwarke, Clemens and Mittal, Mayank and Rudin, Nikita and Hoeller, David and Hutter, Marco},
  journal={arXiv preprint arXiv:2509.10771},
  year={2025}
}
```
