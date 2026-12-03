"""RL action helpers, including optional per-env action delay."""

from __future__ import annotations

import torch

from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction, RelativeJointPositionAction
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg, RelativeJointPositionActionCfg
from isaaclab.utils import configclass


class DelayedJointPositionAction(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        max_d = int(getattr(cfg, "delay_max_steps", 0))
        self._max_d = max_d
        n = env.num_envs
        self._fifo = torch.zeros(n, max_d + 1, self.action_dim, device=env.device)
        self._delay = torch.zeros(n, dtype=torch.long, device=env.device)
        self._cursor = 0

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = torch.arange(self._env.num_envs, device=self._env.device)
        if self._max_d <= 0:
            return
        high = self._max_d + 1
        self._delay[env_ids] = torch.randint(0, high, (len(env_ids),), device=self._env.device)
        self._fifo[env_ids] = 0.0

    def process_actions(self, actions: torch.Tensor) -> None:
        if self._max_d <= 0:
            super().process_actions(actions)
            return
        self._cursor = (self._cursor + 1) % (self._max_d + 1)
        self._fifo[:, self._cursor] = actions
        idx = (self._cursor - self._delay) % (self._max_d + 1)
        delayed = self._fifo[torch.arange(actions.shape[0], device=actions.device), idx]
        super().process_actions(delayed)


class DelayedRelativeJointPositionAction(RelativeJointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        max_d = int(getattr(cfg, "delay_max_steps", 0))
        self._max_d = max_d
        n = env.num_envs
        self._fifo = torch.zeros(n, max_d + 1, self.action_dim, device=env.device)
        self._delay = torch.zeros(n, dtype=torch.long, device=env.device)
        self._cursor = 0

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = torch.arange(self._env.num_envs, device=self._env.device)
        if self._max_d <= 0:
            return
        self._delay[env_ids] = torch.randint(0, self._max_d + 1, (len(env_ids),), device=self._env.device)
        self._fifo[env_ids] = 0.0

    def process_actions(self, actions: torch.Tensor) -> None:
        if self._max_d <= 0:
            super().process_actions(actions)
            return
        self._cursor = (self._cursor + 1) % (self._max_d + 1)
        self._fifo[:, self._cursor] = actions
        idx = (self._cursor - self._delay) % (self._max_d + 1)
        delayed = self._fifo[torch.arange(actions.shape[0], device=actions.device), idx]
        super().process_actions(delayed)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction
    delay_max_steps: int = 0


@configclass
class DelayedRelativeJointPositionActionCfg(RelativeJointPositionActionCfg):
    class_type: type = DelayedRelativeJointPositionAction
    delay_max_steps: int = 0
