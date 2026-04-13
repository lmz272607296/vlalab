# source/hand/hand/tasks/manager_based/chopsticks/__init__.py
import gymnasium as gym
from .chopsticks_env_cfg import ChopsticksEnvCfg

# 注册任务，使得 gym.make("chopsticks-v0") 能够生效
gym.register(
    id="chopsticks-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": ChopsticksEnvCfg,
        "rl_games_cfg_entry_point": f"/deltadisk/dachuang/robot_project/hand/source/hand/config/learning/ppo_chopsticks.yaml",
    },
)