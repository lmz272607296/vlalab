# DexChopsticks
[中文](#中文) | [English](#english)

![DexChopsticks posture](posture.png)
## 中文

### 项目简介

DexChopsticks 面向机械臂与灵巧手协同使用筷子的机器人学习研究。项目目标是把真实世界示教、动作先验、特权状态强化学习和视觉-语言-动作模型连接为可复现的训练与部署流程。

仓库当前提供 Isaac Lab 筷子操作环境、chunk-level 行为克隆、PPO 基线、Q-chunk/FQL 实验脚手架，以及资产格式转换和摆位工具。真实遥操作采集、大规模仿真数据生产、VLA 微调和真实部署仍属于持续建设内容，不应视为已经完整实现。

### 技术路线

总体方案按以下阶段推进：

1. 通过真实遥操作采集机器人示教。
2. 使用 ACT/CVAE chunk-level 行为克隆学习动作先验。
3. 在 Isaac Lab 中利用特权状态强化学习改进策略。
4. 生成大规模、多样化的仿真轨迹。
5. 使用真实与仿真数据微调 VLA，并完成部署验证。

该路线描述项目方向；各阶段的可用程度以“项目状态与路线图”和实际代码为准。

### 核心模块

- **Isaac Lab 环境**：`chopsticks-v0` 提供任务观测、奖励、安全约束、相机配置、接触参数调优和默认姿态配置。
- **行为克隆**：`scripts/bctrain/` 实现基于 ACT/CVAE 的 chunk-level BC，包括数据清理、验证集划分、训练、验证和推理。详见 [`scripts/bctrain/README.md`](scripts/bctrain/README.md)。
- **PPO 基线**：`scripts/rl_games/` 提供面向当前任务的 PPO 训练入口。
- **Q-chunk/FQL**：`scripts/qc_fql/` 提供结合 ACT prior 的 Q-chunk/FQL 训练脚手架。详见 [`scripts/qc_fql/README.md`](scripts/qc_fql/README.md)。
- **资产转换与诊断**：`scripts/urdftrans/` 包含 URDF 清理、URDF/USD 转换及运行时诊断工具。
- **旧版摆位工具**：`scripts/isaacgym_pose_tool/` 是基于旧 Isaac Gym 的姿态查看和摆位工具，需要独立环境。详见 [`scripts/isaacgym_pose_tool/README.md`](scripts/isaacgym_pose_tool/README.md)。

### 仓库结构

```text
.
├── source/hand/                 # Isaac Lab 扩展、任务、资产与配置
├── scripts/bctrain/             # ACT/CVAE 行为克隆流程
├── scripts/rl_games/            # PPO 基线
├── scripts/qc_fql/              # ACT prior Q-chunk/FQL 脚手架
├── scripts/urdftrans/           # URDF/USD 转换与诊断
├── scripts/isaacgym_pose_tool/  # 旧 Isaac Gym 摆位工具
├── tests/                       # 单元与配置测试
└── posture.png                  # 项目姿态示意图
```

### 环境要求

- Linux
- Python 3.10 或更高版本
- NVIDIA GPU 及兼容驱动
- NVIDIA Isaac Sim
- NVIDIA Isaac Lab

请先按所用版本的官方说明安装 Isaac Sim 与 Isaac Lab。`scripts/isaacgym_pose_tool/` 依赖旧 Isaac Gym，应放在单独的 Python 环境中，避免与 Isaac Lab 依赖混用。

### 安装

在已配置 Isaac Lab 的 Python 环境中，从仓库根目录执行：

```bash
python -m pip install -e source/hand
```

### 快速开始

以下命令仅作为现有入口示例。运行前请检查本机数据/资产路径、WandB 和 GPU 配置；详见[数据、模型与可移植性](#数据模型与可移植性)。

行为克隆数据准备、训练与评估：

```bash
python scripts/bctrain/clean_data.py
python scripts/bctrain/make_validation_split.py
python scripts/bctrain/bc_train.py
python scripts/bctrain/eval_validation.py
python scripts/bctrain/run_inference.py
```

PPO 基线训练：

```bash
python scripts/rl_games/train.py --headless
```

在 CPU 上检查 Q-chunk/FQL 配置而不启动训练：

```bash
python scripts/qc_fql/train.py \
  --config source/hand/config/learning/qchunk_chopsticks.yaml \
  --dry-run --device cpu
```

启动旧 Isaac Gym 摆位工具（使用其独立环境）：

```bash
python scripts/isaacgym_pose_tool/viewer.py
```

完整测试命令：

```bash
pytest tests -q
```

### 配置入口

- `source/hand/config/task/`：Isaac Lab 任务、场景和环境参数。
- `source/hand/config/learning/`：学习算法配置，包括 `qchunk_chopsticks.yaml`。
- `source/hand/hand/tasks/`：任务注册与环境实现。
- `scripts/bctrain/`：BC 训练脚本、Hydra 配置引用和模型实现。
- `scripts/rl_games/train.py`：PPO 训练入口及运行参数。
- `scripts/qc_fql/train.py`：Q-chunk/FQL 配置加载和 dry-run 入口。

### 项目状态与路线图

**当前仓库包含**：`chopsticks-v0` Isaac Lab 环境、ACT/CVAE 行为克隆流程、PPO 基线、ACT prior Q-chunk/FQL 脚手架、URDF/USD 工具，以及旧 Isaac Gym 摆位工具。

**总体路线图**：完善真实遥操作示教采集与数据规范，稳定动作先验和特权状态强化学习，扩展大规模仿真轨迹生成，并推进 VLA 微调、迁移和真实机器人部署。不同模块仍处于不同成熟度，使用前请检查配置、资产和实验依赖。

### 数据、模型与可移植性

仓库尚未完全消除本机环境假设：BC Hydra 配置、Q-chunk 默认值、任务注册、环境资产路径以及奖励侧专家模型加载仍可能包含本机绝对路径；PPO 脚本会设置 `CUDA_VISIBLE_DEVICES`；WandB 的组织与项目配置也需要使用者核对。迁移到新机器或集群时，请优先审查这些入口。

数据集、checkpoint、生成的 USD、`outputs/` 和诊断文件可能体积较大或包含环境相关信息。公开仓库前应逐项决定是否发布；需要发布的大文件应使用 Git LFS 或外部对象存储，并记录版本、来源和生成方式。

### 许可证

根目录当前没有 `LICENSE` 文件，因此本项目尚未声明开源许可证。在选择许可证前，请同时审查第三方代码文件头、Isaac 相关依赖条款以及机器人和场景资产的授权范围。

## English

### Overview

DexChopsticks is a robotics learning project for coordinated chopstick manipulation with a robot arm and dexterous hand. Its goal is to connect real-world demonstrations, action priors, privileged-state reinforcement learning, and vision-language-action models in a reproducible training and deployment pipeline.

The repository currently provides an Isaac Lab chopstick manipulation environment, chunk-level behavior cloning, a PPO baseline, Q-chunk/FQL experimentation scaffolding, and asset conversion and pose tools. Real teleoperation collection, large-scale simulation data generation, VLA fine-tuning, and physical deployment remain ongoing parts of the broader roadmap and should not be considered fully implemented.

### Research Pipeline

The overall project proceeds through these stages:

1. Collect robot demonstrations through real-world teleoperation.
2. Learn an action prior with ACT/CVAE chunk-level behavior cloning.
3. Improve the policy with privileged-state reinforcement learning in Isaac Lab.
4. Generate large-scale and diverse simulation trajectories.
5. Fine-tune a VLA model with real and simulated data, then validate deployment.

This pipeline describes the project direction. Refer to “Status and Roadmap” and the implementation for the current availability of each stage.

### Core Modules

- **Isaac Lab environment**: `chopsticks-v0` provides task observations, rewards, safety constraints, camera configuration, contact tuning, and default pose configuration.
- **Behavior cloning**: `scripts/bctrain/` implements ACT/CVAE chunk-level BC, including data cleaning, validation splitting, training, evaluation, and inference. See [`scripts/bctrain/README.md`](scripts/bctrain/README.md).
- **PPO baseline**: `scripts/rl_games/` provides a PPO training entry point for the current task.
- **Q-chunk/FQL**: `scripts/qc_fql/` provides Q-chunk/FQL training scaffolding built around an ACT prior. See [`scripts/qc_fql/README.md`](scripts/qc_fql/README.md).
- **Asset conversion and diagnostics**: `scripts/urdftrans/` contains URDF cleanup, URDF/USD conversion, and runtime diagnostic tools.
- **Legacy pose tool**: `scripts/isaacgym_pose_tool/` is a pose inspection and setup utility based on legacy Isaac Gym and requires a separate environment. See [`scripts/isaacgym_pose_tool/README.md`](scripts/isaacgym_pose_tool/README.md).

### Repository Layout

```text
.
├── source/hand/                 # Isaac Lab extension, tasks, assets, and configuration
├── scripts/bctrain/             # ACT/CVAE behavior cloning pipeline
├── scripts/rl_games/            # PPO baseline
├── scripts/qc_fql/              # ACT-prior Q-chunk/FQL scaffolding
├── scripts/urdftrans/           # URDF/USD conversion and diagnostics
├── scripts/isaacgym_pose_tool/  # Legacy Isaac Gym pose tool
├── tests/                       # Unit and configuration tests
└── posture.png                  # Project posture image
```

### Requirements

- Linux
- Python 3.10 or later
- NVIDIA GPU with a compatible driver
- NVIDIA Isaac Sim
- NVIDIA Isaac Lab

Install Isaac Sim and Isaac Lab according to the official instructions for the versions you use. `scripts/isaacgym_pose_tool/` depends on legacy Isaac Gym and should run in a separate Python environment to avoid mixing its dependencies with Isaac Lab.

### Installation

From the repository root, use a Python environment configured for Isaac Lab:

```bash
python -m pip install -e source/hand
```

### Quick Start

The commands below are entry-point examples. Before running them, review local data and asset paths, WandB settings, and GPU configuration; see [Data, Models, and Portability](#data-models-and-portability).

Prepare data, train, and evaluate behavior cloning:

```bash
python scripts/bctrain/clean_data.py
python scripts/bctrain/make_validation_split.py
python scripts/bctrain/bc_train.py
python scripts/bctrain/eval_validation.py
python scripts/bctrain/run_inference.py
```

Train the PPO baseline:

```bash
python scripts/rl_games/train.py --headless
```

Validate the Q-chunk/FQL configuration on CPU without starting training:

```bash
python scripts/qc_fql/train.py \
  --config source/hand/config/learning/qchunk_chopsticks.yaml \
  --dry-run --device cpu
```

Launch the legacy Isaac Gym pose tool from its separate environment:

```bash
python scripts/isaacgym_pose_tool/viewer.py
```

Full test command:

```bash
pytest tests -q
```

### Configuration Entry Points

- `source/hand/config/task/`: Isaac Lab task, scene, and environment parameters.
- `source/hand/config/learning/`: Learning configuration, including `qchunk_chopsticks.yaml`.
- `source/hand/hand/tasks/`: Task registration and environment implementation.
- `scripts/bctrain/`: BC training scripts, Hydra configuration references, and model implementation.
- `scripts/rl_games/train.py`: PPO training entry point and runtime parameters.
- `scripts/qc_fql/train.py`: Q-chunk/FQL configuration loading and dry-run entry point.

### Status and Roadmap

**Currently included**: the `chopsticks-v0` Isaac Lab environment, ACT/CVAE behavior cloning pipeline, PPO baseline, ACT-prior Q-chunk/FQL scaffolding, URDF/USD tools, and legacy Isaac Gym pose tool.

**Overall roadmap**: complete real teleoperation demonstration collection and data specifications, stabilize action-prior and privileged-state reinforcement learning, scale simulation trajectory generation, and advance VLA fine-tuning, transfer, and physical robot deployment. Modules are at different maturity levels; check their configuration, assets, and experiment dependencies before use.

### Data, Models, and Portability

The repository does not yet eliminate every machine-specific assumption. BC Hydra configuration, Q-chunk defaults, task registration, environment asset paths, and reward-side expert loading may still contain local absolute paths. The PPO script sets `CUDA_VISIBLE_DEVICES`, and users must also review the WandB organization and project settings. Audit these entry points first when moving to another workstation or cluster.

Datasets, checkpoints, generated USD files, `outputs/`, and diagnostic artifacts may be large or environment-specific. Decide explicitly which artifacts should be public before publishing the repository. Use Git LFS or external object storage for large files that must be distributed, and document their versions, provenance, and generation process.

### License

There is currently no root `LICENSE` file, so this project does not yet declare an open-source license. Before selecting one, review third-party source headers, the terms of Isaac-related dependencies, and the licensing scope of robot and scene assets.
