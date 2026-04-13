# DexChopsticks: 基于 VLA 的灵巧手筷子操纵项目

本项目旨在使用 21 自由度灵巧手（16手+5臂）实现高精度的筷子夹取任务，最终部署于 OpenVLA 模型。

## 🚀 项目阶段规划
1. **Real-Teleop**: 真机动捕数据采集（HDF5格式）。
2. **Seed Expert**: 训练轻量级 BC 策略，将“死轨迹”转化为“活种子”。
3. **Sim-Augmentation**: 在 Isaac Lab 中利用种子模型引导 RL 训练，生成数百万条合成数据。
4. **VLA Fine-tuning**: 微调 OpenVLA，实现泛化操纵。

## 📁 核心代码说明

### 1. 执行脚本 (`scripts/`)
*   `train_bc.py`: **阶段二核心**。读取真机 HDF5 数据，训练 `SeedExpertPolicy`。
*   `rl_games/train.py`: **阶段三启动器**。使用 Hydra 加载配置，启动并行仿真训练。通过 `RlGamesVecEnvWrapper` 对接 Isaac Lab。
*   `generate_data.py`: **阶段四准备**。使用训练好的专家策略在仿真中运行，保存为 RLDS 格式数据集。

### 2. 环境配置 (`source/hand/tasks/...`)
*   `chopsticks_env_cfg.py`: 定义仿真世界的“物理规则”。
    *   `SceneCfg`: 配置机器手、筷子及物体的 USD 资产、摩擦力及初始位姿。
    *   `ActionsCfg`: 动作映射（将网络输出转换为关节 Target Position）。
    *   `RewardsCfg`: 融合了任务奖励（接近物体）与**专家引导奖励**（模仿阶段二的模型）。
*   `mdp/rewards.py`: 存放自定义奖励函数，是 BC 专家模型与 RL 训练的耦合接口。

### 3. 专家逻辑 (`source/hand/expert/`)
*   `model.py`: 存放种子模型的 PyTorch 结构。它在 RL 训练期间被加载，为 Agent 提供“示范动作”参考。

## 🛠️ 如何运行

### 阶段二：训练种子模型
```bash
python scripts/train_bc.py --data_path ./data/expert_demos.hdf5