"""Headless gym.make + reset/step smoke for PickPlaceMulti.

    /isaac-sim/python.sh /leisaac/scripts/pick_place_multi/smoke.py \
        --headless --enable_cameras --device cuda:0 --task LeIsaac-SO101-PickPlaceMulti-Cube-v0
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="LeIsaac-SO101-PickPlaceMulti-Cube-v0")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=30)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

from _bootstrap import ensure_leisaac_on_path  # noqa: E402
ensure_leisaac_on_path()

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import leisaac  # noqa: E402,F401
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def main() -> None:
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    if hasattr(env_cfg, "use_teleop_device") and not getattr(env_cfg, "rl_action_mode", None):
        env_cfg.use_teleop_device("so101leader")
    env: ManagerBasedRLEnv = gym.make(args.task, cfg=env_cfg).unwrapped
    env.reset()
    print("PPM_RESET_OK", args.task, "num_envs", env.num_envs, flush=True)
    if hasattr(env, "ppm"):
        print("PPM_TARGET", int(env.ppm.target_slot[0].item()), "layout", int(env.ppm.layout_id[0].item()), flush=True)
    action = torch.zeros(env.action_space.shape, device=env.device)
    for i in range(args.steps):
        obs, rew, terminated, truncated, info = env.step(action)
        if i == 0:
            keys = list(obs.keys()) if isinstance(obs, dict) else type(obs)
            print("PPM_OBS_KEYS", keys, flush=True)
    env.reset()
    if hasattr(env, "ppm"):
        print("PPM_RESET2_TARGET", int(env.ppm.target_slot[0].item()), flush=True)
    print("PPM_SMOKE_OK", flush=True)
    env.close()
    app.close()


if __name__ == "__main__":
    main()
