import argparse
import sys
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"  

from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser(description="Train an RL agent with RL-Games via Hydra.")

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

sys.argv =[sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# --- App 启动后，导入其它依赖 ---
import hydra
from omegaconf import DictConfig, OmegaConf
import gymnasium as gym
import torch

from rl_games.common import env_configurations, vecenv
from rl_games.common.algo_observer import IsaacAlgoObserver
from rl_games.torch_runner import Runner


import hand.tasks  # noqa: F401
from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper

@hydra.main(version_base=None, config_path="../../source/hand/config/learning", config_name="ppo_chopsticks.yaml")
def main(cfg: DictConfig):

    print(OmegaConf.to_yaml(cfg))
    
    task_name = cfg.task_name  # 例如 "Isaac-Chopsticks-v0"

    import yaml
    env_spec = gym.spec(task_name)
    rl_config_path = env_spec.kwargs["rl_games_cfg_entry_point"]
    
    with open(rl_config_path, "r") as f:
        agent_cfg = yaml.safe_load(f)

    env_cfg_class = env_spec.kwargs.get("env_cfg_entry_point")

    env_cfg = env_cfg_class()

    env = gym.make(task_name, cfg=env_cfg)


    # 包装为 RL-Games 兼容的环境
    rl_device = cfg.device if hasattr(cfg, 'device') else "cuda:0"
    env = RlGamesVecEnvWrapper(env, rl_device, clip_obs=100.0, clip_actions=100.0)

    # 注册到 RL-Games 内部引擎
    vecenv.register(
        "IsaacRlgWrapper", lambda config_name, num_actors, **kwargs: RlGamesGpuEnv(config_name, num_actors, **kwargs)
    )
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kwargs: env})

    # 设置环境数量与种子
    agent_cfg["params"]["config"]["num_actors"] = env.unwrapped.num_envs
    agent_cfg["params"]["seed"] = cfg.seed if hasattr(cfg, 'seed') else 42

    # 启动 RL-Games 训练 Runner
    runner = Runner(IsaacAlgoObserver())
    runner.load(agent_cfg)
    runner.reset()
    
    print("\n[INFO] 开始使用 RL-Games 训练 PPO 模型...\n")
    runner.run({"train": True, "play": False})

    # 关闭环境
    env.close()

if __name__ == "__main__":
    main()
    simulation_app.close()