"""Target-command accessors for PickPlaceMulti.

The target is stored on ``env.ppm`` by the reset event.
"""

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnv

from .events import get_target_slot
from .observations import target_onehot


def get_task_description(env: ManagerBasedRLEnv, env_id: int = 0) -> str:
    return env.ppm.task_nl[env_id]


__all__ = ["get_target_slot", "target_onehot", "get_task_description"]
