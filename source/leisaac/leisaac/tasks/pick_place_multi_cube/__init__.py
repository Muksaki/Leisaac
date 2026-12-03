import gymnasium as gym

gym.register(
    id="LeIsaac-SO101-PickPlaceMulti-Cube-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.pick_place_multi_cube_env_cfg:PickPlaceMultiCubeEnvCfg",
    },
)
