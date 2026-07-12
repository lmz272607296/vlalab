# Isaac Gym 筷子摆位工具

## 1. 工具用途

这个工具用于在**旧 Isaac Gym** 里手动摆放**两根筷子**，并同时微调机器人关节。

它的目标不是训练，而是帮助你在可视化界面里慢慢把筷子挪到合适位置，最后保存：

- 机器人当前 arm / hand 关节角
- 两根筷子的世界位姿
- 两根筷子相对 `palm_lower` 的位姿

后续你可以把这个结果直接抄回 Isaac Lab 或其他仿真环境里。

## 2. 相关文件

- 主配置：`scripts/isaacgym_pose_tool/config.py`
- 主程序：`scripts/isaacgym_pose_tool/viewer.py`
- 输出文件：`scripts/isaacgym_pose_tool/outputs/latest_pose.json`

## 3. 运行环境

请使用旧 Isaac Gym 的 conda 环境：

```bash
conda activate isaacgym
```

不要用 `openpi/.venv`。

## 4. 快速开始

### 4.1 正常可视化运行

```bash
python scripts/isaacgym_pose_tool/viewer.py
```

说明：
- 会打开 Isaac Gym viewer
- 加载机器人和两根筷子
- 机器人手部会直接初始化到你提供的**无偏置 16 维姿态**

### 4.2 Headless 自检

如果你只是想先确认工具链没问题，可以运行：

```bash
python scripts/isaacgym_pose_tool/viewer.py --headless --smoke-steps 2 --save-on-exit
```

说明：
- 不打开 viewer
- 只跑 2 步仿真
- 加了 `--save-on-exit` 才会保存当前位姿到 JSON

### 4.3 指定 GPU

```bash
python scripts/isaacgym_pose_tool/viewer.py --compute-device-id 0 --graphics-device-id 0
```

### 4.4 从上次保存的位姿继续

如果已经保存过 `outputs/latest_pose.json`，可以从上次的手部和筷子位姿启动：

```bash
python scripts/isaacgym_pose_tool/viewer.py --load-pose scripts/isaacgym_pose_tool/outputs/latest_pose.json --hand-motion-speed 0.5
```

说明：
- `--load-pose` 会恢复 `hand0-hand15` 和两根筷子的世界位姿
- `--hand-motion-speed` 控制运行中 `set hand` 的手指目标速度，单位是 `rad/s`

## 5. 启动后默认状态

### 5.1 机器人

机器人使用：

- `source/hand/assets/urdf/vlaarm.urdf`

默认 arm 初始姿态在：

- `scripts/isaacgym_pose_tool/config.py:15`

### 5.2 手部默认初始姿态

手部会直接初始化为你给的**无偏置**姿态：

```text
[-1.1519, 0.3403, 2.0682, 0.5585,
 -0.6615, 0.0663, 1.8047, 1.2217,
  0.8029, 0.5864, 1.8151, 0.1449,
  1.0664, -0.2793, 1.5708, 0.7505]
```

定义位置：

- `scripts/isaacgym_pose_tool/config.py:17`

### 5.3 两根筷子的默认初始位姿

定义位置：

- `scripts/isaacgym_pose_tool/config.py:24`

当前默认值只是一个方便看见和开始调整的粗初始值：

- `chopstick_1`: `[0.12, 0.03, 0.22]`
- `chopstick_2`: `[0.12, -0.03, 0.22]`

你后续会通过 viewer 慢慢把它们挪到手里。

## 6. 键盘控制说明

### 6.1 选择当前控制对象

- `0`：切换到机器人关节模式
- `1`：选中 `chopstick_1`
- `2`：选中 `chopstick_2`

### 6.2 选择当前模式

- `t`：平移模式（translate）
- `r`：旋转模式（rotate）

### 6.3 选择当前轴

- `x`：X 轴
- `y`：Y 轴
- `z`：Z 轴

### 6.4 微调

- `[`：沿当前轴负方向调整
- `]`：沿当前轴正方向调整

### 6.5 机器人关节模式

- `n`：切换到下一个关节
- `p`：切换到上一个关节

说明：
- 在 `robot_joint` 模式下，`[` 和 `]` 只调整手部关节
- 当前关节序号是手部逻辑序号 `0-15`，严格对应 URDF 里的 `hand0` 到 `hand15`

### 6.6 步长调整

- `-`：减小当前步长
- `=`：增大当前步长

逻辑：
- 如果当前是 `robot_joint` 模式，就改关节步长
- 如果当前是 `translate` 模式，就改平移步长
- 如果当前是 `rotate` 模式，就改旋转步长

### 6.7 其他控制

- `space`：暂停 / 继续仿真
- `backspace`：重置到初始姿态
- `s`：立即保存当前位姿
- `esc`：退出程序

## 7. 终端命令说明

viewer 运行过程中，你也可以直接在终端输入命令。

### 7.1 设置筷子位置

```text
set chop1 pos 0.12 0.03 0.18
set chop2 pos 0.12 -0.03 0.18
```

含义：
- 直接设置筷子世界坐标 `x y z`

### 7.2 设置筷子旋转

```text
set chop1 rpy 1.57 0 0
set chop2 rpy 0 0 -0.2
```

含义：
- 直接设置世界坐标下的 `roll pitch yaw`

### 7.3 直接设置四元数

```text
set chop2 quat 0 0 0 1
```

### 7.4 设置机器人某个关节

```text
set joint 7 0.85
joint 7
select joint 7
set hand -1.15 0.34 2.06 0.55 -0.66 0.06 1.80 1.22 0.80 0.58 1.81 0.14 1.06 -0.27 1.57 0.75
```

注意：
- 这里的 `7` 是手部逻辑索引，严格对应 URDF 里的 `hand7`
- `set joint 7 0.85` 会直接设置 `hand7` 的目标角
- `joint 7` 和 `select joint 7` 会把当前键盘控制关节跳转到 `hand7`
- `set hand` 后面一次粘贴 16 个弧度值，会按顺序设置 `hand0` 到 `hand15` 的目标姿态
- `set hand` 不会瞬移手指，会按 `--hand-motion-speed` 的速度逐步移动过去
- 程序会自动裁剪到关节限制范围内

选择对象或关节时，终端会打印当前控制目标：

```text
control robot_joint hand7
control chopstick_1 mode=translate axis=x
```

设置或微调某个手部关节时，终端会用 `set joint xx` 信息头打印当前目标值：

```text
set joint 7 hand7 target=0.8500
```

### 7.5 其他命令

```text
print
save
reset
```

含义：
- `print`：打印当前状态摘要
- `save`：保存当前位姿
- `reset`：恢复初始姿态

默认不会周期性刷屏打印筷子位姿；需要查看时手动输入 `print`。

## 8. 输出文件说明

保存后会写入：

- `scripts/isaacgym_pose_tool/outputs/latest_pose.json`

内容包括：

### 8.1 机器人关节状态

- `arm_joint_positions`
- `hand_joint_positions`

### 8.2 每根筷子的世界位姿

- `world_position`
- `world_quaternion`
- `world_rpy`

### 8.3 每根筷子相对 `palm_lower` 的位姿

- `palm_lower_relative_position`
- `palm_lower_relative_quaternion`

### 8.4 元数据

- 机器人 URDF 路径
- 筷子 URDF 路径
- 手掌 link 名：`palm_lower`

## 9. 相对位姿的含义

工具会实时读取：

- 机器人 `palm_lower` 刚体的世界位姿
- 每根筷子 actor root 的世界位姿

然后计算：

```text
T_rel = inverse(T_palm_lower) * T_chopstick
```

所以保存出来的相对位姿，是后面你最方便抄回主项目的结果。

## 10. 默认步长

定义位置：

- `scripts/isaacgym_pose_tool/config.py:29`

当前值：

- 平移步长：`0.002`
- 旋转步长：`0.02 rad`
- 关节步长：`0.02 rad`

如果你觉得太大或者太小：

1. 可以运行时按 `-` / `=` 调整
2. 也可以直接改 `config.py`

## 11. 推荐使用流程

建议你这样使用：

1. 启动工具：

```bash
conda activate isaacgym
python scripts/isaacgym_pose_tool/viewer.py
```

2. 先按 `1` 选中第一根筷子
3. 按 `t` 进入平移模式
4. 按 `x / y / z` 选轴
5. 按 `[` / `]` 粗调位置
6. 按 `r` 进入旋转模式，继续调姿态
7. 按 `2` 调第二根筷子
8. 按 `0` 切回机器人关节模式，用 `n/p` 选手部关节，或在终端输入 `joint 7` 快速跳到 `hand7`
9. 终端里用 `print` 看当前相对位姿
10. 满意后按 `s` 或输入 `save`

## 12. 当前已经验证通过的内容

### 12.1 Helper 测试

```bash
conda run -n isaacsim pytest tests/test_isaacgym_pose_tool.py -q
```

当前结果：

- `14 passed`

### 12.2 旧 Isaac Gym 运行 smoke

```bash
conda run -n isaacgym python scripts/isaacgym_pose_tool/viewer.py --headless --smoke-steps 2 --save-on-exit
```

当前结果：

- 能成功加载机器人和双筷子
- 能跑 2 步仿真
- 使用 `--save-on-exit` 时能保存 `latest_pose.json`

## 13. 当前限制

这版工具目前是：

- **键盘粗调**
- **终端精调**

还没有实现：

- 真正的鼠标 3D 拖拽 gizmo

这是有意为之，因为在 VNC/远程桌面下，键盘和数值输入往往比鼠标 3D 拖拽更稳定。

## 14. 如果后面要扩展

你后面如果觉得需要，我可以继续加：

- 更详细的 startup 信息（DOF 名称、link 索引）
- 更丰富的 `print` 状态输出
- 直接按 joint name 调关节，而不是只按 `hand0-hand15` 逻辑索引
- 多个保存槽位（而不是只写 `latest_pose.json`）
- 鼠标近似拖拽
