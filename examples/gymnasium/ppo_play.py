"""Gymnasium PPO playback template."""

import argparse

from rll_rl.env_wrappers import GymnasiumEnvWrapper
from rll_rl.ppo import PPORunner, PPORunnerCfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--env-id", default="Pendulum-v1")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--device", default=None)
    parser.add_argument("--render-mode", default="human")
    parser.add_argument(
        "--export-deploy",
        action="store_true",
        help="Export deploy.json for sim2sim validation.",
    )
    parser.add_argument(
        "--deploy-output",
        default="deploy.json",
        help="Output path for deploy.json (default: deploy.json).",
    )
    args = parser.parse_args()

    env = GymnasiumEnvWrapper.make(
        args.env_id, device=args.device, render_mode=args.render_mode
    )
    runner = PPORunner(env, PPORunnerCfg(device=str(env.device)), log_dir=".")
    runner.load(args.checkpoint)

    if args.export_deploy:
        _export_deploy_json(env, runner, args.deploy_output)

    policy = runner.get_inference_policy()
    try:
        for _ in range(args.episodes):
            obs = env.reset()
            done = False
            while not done:
                obs, _reward, done_tensor, _info = env.step(policy(obs))
                done = bool(done_tensor.item())
    finally:
        env.close()


def _export_deploy_json(env, runner, output_path: str) -> None:
    """Export deployment configuration for sim2sim validation."""
    import json
    from pathlib import Path

    cfg = {
        "format_version": 1,
        "step_dt": 0.02,
        "actuator": {
            "stiffness": [1.0],
            "damping": [0.1],
        },
        "actions": {
            "concat": {
                "all": {
                    "dim": 1,
                    "keys": ["JointPositionAction"],
                }
            },
            "JointPositionAction": {
                "dim": [env.action_dim],
                "type": "joint_position",
                "scale": [1.0] * env.action_dim,
                "offset": [0.0] * env.action_dim,
                "clip": [[-1.0, 1.0]] * env.action_dim,
            },
        },
        "observations": {
            "concat": {
                "obs": {
                    "dim": 1,
                    "keys": ["policy"],
                }
            },
            "policy": {
                "dim": [env.obs_dim],
                "type": "array",
                "scale": [1.0] * env.obs_dim,
                "offset": [0.0] * env.obs_dim,
                "clip": [[-100.0, 100.0]] * env.obs_dim,
            },
        },
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"Exported deploy.json to: {output_path}")


if __name__ == "__main__":
    main()
