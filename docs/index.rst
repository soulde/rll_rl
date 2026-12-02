RLL-RL Documentation
====================

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Guide
   
   guide/overview
   guide/installation
   guide/configuration
   guide/contribution

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: API Reference
   
   api/algorithms
   api/env
   api/extensions
   api/models
   api/modules
   api/runners
   api/storage
   api/utils

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Project Links

   GitHub Repository <https://github.com/soulde/rll_rl>

**RLL-RL** is a GPU-accelerated, lightweight learning library for robotics research. Its compact design allows
researchers to prototype and test new ideas without the overhead of modifying large, complex libraries. It supports
multi-GPU training and includes on-policy, off-policy, and teacher-student methods.

Key Features
------------

- **Minimal, readable codebase** with clear extension points for rapid prototyping.
- **Multiple on- and off-policy methods:** PPO, AMP, DistillationPPO, FastSAC, and TD-MPC2.
- **Teacher-student training:** Distillation plus DAgger data aggregation through dedicated runners.
- **High-throughput training** with native Multi-GPU support.
- **Proven performance** in numerous research publications.

Learning Environments
---------------------

Related robot learning libraries include:

- `Isaac Lab <https://github.com/isaac-sim/IsaacLab>`_ (built on top of NVIDIA Isaac Sim)
- `Legged Gym <https://github.com/leggedrobotics/legged_gym>`_ (built on top of NVIDIA Isaac Gym)
- `mjlab <https://github.com/mujocolab/mjlab>`_ (built on top of MuJoCo Warp)
- `MuJoCo Playground <https://github.com/google-deepmind/mujoco_playground>`_ (built on top of MuJoCo MJX and Warp)

Citation
--------

This project builds on the research described in the original `RSL-RL paper <https://arxiv.org/abs/2509.10771>`_:

.. code-block:: text

   @article{schwarke2025rslrl,
     title={RSL-RL: A Learning Library for Robotics Research},
     author={Schwarke, Clemens and Mittal, Mayank and Rudin, Nikita and Hoeller, David and Hutter, Marco},
     journal={arXiv preprint arXiv:2509.10771},
     year={2025}
   }

