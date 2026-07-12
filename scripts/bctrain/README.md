# BC/ACT 训练模块说明

本目录实现的是一个面向筷子操作数据的离线模仿学习模块。严格来说，它不是“最简单的单步 BC”，而是一个基于 ACT（Action Chunking with Transformers）的 chunk-level BC 策略，并在训练时加入了 CVAE（Conditional Variational Auto-Encoder）潜变量。

这套代码的目标是：给定当前手部关节观测，预测未来一段长度为 `chunk_size` 的关节目标序列，从而得到比单步回归更平滑、更稳定的专家动作先验。

当前这套训练配置使用的是 `16` 维手部关节位置，不包含机械臂的额外维度。根据 `data_cleaned/cleaning_report.json`，清洗后共有 `70` 条轨迹、`5076` 个监督样本。

## 1. 目录结构

| 路径 | 作用 |
| --- | --- |
| `clean_data.py` | 离线清洗原始示教轨迹，并导出训练用 HDF5 数据集 |
| `bc_train.py` | 数据集封装、训练循环、验证、日志、checkpoint 保存 |
| `model.py` | ACT/CVAE 策略网络定义与推理辅助接口 |
| `data/` | 原始 `.npy` 轨迹 |
| `data_cleaned/` | 清洗后的 HDF5 数据与清洗报告 |
| `scripts/outputs/` | Hydra 运行输出目录 |
| `weights/` | 按训练时间戳归档的模型权重与归一化统计 |
| `validation/` | 独立验证集与离线评估结果 |

## 2. 一句话总结这套模型

如果用数学语言概括，这个模型学习的是条件分布：

```text
p_theta(A_t | o_t)
```

其中：

| 符号 | 含义 |
| --- | --- |
| `o_t` | 时刻 `t` 的观测向量，这里是当前手部关节位置 |
| `A_t` | 从时刻 `t` 开始的未来动作块，长度为 `K = chunk_size` |
| `theta` | 解码器和其他可学习参数 |

更具体地，这里学习的不是单个动作 `a_t`，而是一个动作块：

```text
A_t = [a_t, a_{t+1}, ..., a_{t+K-1}]
```

这就是 ACT 中 “Action Chunking” 的含义：一次前向传播输出多个未来动作，而不是只输出一步。

## 3. 这部分代码如何把轨迹变成监督学习问题

### 3.1 原始轨迹的数学形式

假设第 `e` 条示教轨迹写成：

```text
q^(e) = [q_0^(e), q_1^(e), ..., q_T^(e)]
```

其中：

| 符号 | 含义 |
| --- | --- |
| `e` | 轨迹编号 |
| `T` | 该轨迹的最后一个时间索引 |
| `q_t^(e)` | 第 `e` 条轨迹在时刻 `t` 的 `16` 维关节位置向量 |

在 `clean_data.py::build_outputs` 中，监督信号的构造方式是：

```text
o_t = q_t
a_t = q_{t+1}
```

也就是说：

1. 输入观测是当前时刻的手部姿态。
2. 监督目标是下一时刻的手部姿态。

因此，这里的 “action” 实际上是“下一个关节位置目标”，本质上是一个 one-step position target，而不是力矩，也不是速度。

### 3.2 为什么还能训练 chunk-level 策略

虽然 HDF5 里存的是单步 `actions`，但 `bc_train.py::ChopstickACTDataset` 在 `auto_chunk=True` 时会把它们自动拼成滑动窗口：

```text
A_t = [a_t, a_{t+1}, ..., a_{t+K-1}]
```

如果轨迹尾部剩余长度不足 `K`，代码会重复该轨迹最后一个动作做 padding：

```text
A_t = [a_t, ..., a_T, a_T, ..., a_T]
```

这里有一个非常关键的实现细节：chunk 构造严格受 `episode_ends` 约束，不会跨轨迹拼接未来动作。这一点非常重要，否则模型会学到“一个演示的结尾接另一个演示的开头”，造成错误监督。

## 4. 数据清洗流程 `clean_data.py`

`clean_data.py` 做的不是简单格式转换，而是一套轨迹级预处理流水线。整体逻辑是：

```text
原始 .npy -> 轨迹合法性检查 -> 跳变修复 -> 静止段裁剪 -> 平滑 -> HDF5 导出
```

### 4.1 轨迹合法性检查 `validate_traj`

每条轨迹必须满足：

1. 是二维数组。
2. 形状为 `[T, 16]`。
3. 长度至少为 `3`。
4. 不含 `NaN` 或 `Inf`。

这一步确保训练数据处于统一的几何语义下：每一帧都是 `16` 维手部关节位置。

### 4.2 跳变阈值估计 `compute_jump_thresholds`

先对所有合法轨迹计算相邻帧差分：

```text
Delta q_t = q_{t+1} - q_t
```

对每个关节维度 `j`，统计全数据的 `99` 分位数，再定义跳变阈值：

```text
tau_j = max(0.12, 2 * P99(|Delta q_{:,j}|))
```

其中：

| 符号 | 含义 |
| --- | --- |
| `Delta q_t` | 相邻两帧关节位置差 |
| `j` | 关节维度索引 |
| `P99` | 第 `99` 分位数 |
| `tau_j` | 第 `j` 个关节的跳变检测阈值 |

这相当于做了一个数据驱动的异常步长估计，并设置下界 `0.12`，避免阈值因数据过于平稳而退化得过小。

### 4.3 跳变修复 `repair_jumps`

如果某一时刻满足：

```text
exists j, s.t. |Delta q_{t,j}| > tau_j
```

则把 `t+1` 时刻记为可疑点，并将所有可疑点从“好点集合”中剔除。之后对每个关节维度分别做线性插值：

```text
q_repaired[:, j] = interp(full_idx, good_idx, q[good_idx, j])
```

这里：

| 术语 | 含义 |
| --- | --- |
| `full_idx` | 完整时间索引 |
| `good_idx` | 未被判为异常的时间索引 |
| `interp` | 一维线性插值 |

因此，这一步不是直接删除异常帧，而是利用前后正常帧重建一条连续轨迹。

### 4.4 静止段裁剪 `trim_idle`

先定义帧间“运动速度”：

```text
v_t = ||q_{t+1} - q_t||_2
```

其中 `||.||_2` 是欧氏范数。然后根据轨迹自身的运动统计自适应设置激活阈值：

```text
m = clip(0.1 * P90(v), 0.004, 0.010)
```

其中：

| 符号 | 含义 |
| --- | --- |
| `v_t` | 第 `t` 个时间间隔的整体运动幅度 |
| `P90(v)` | 速度序列的第 `90` 分位数 |
| `clip(x, a, b)` | 将 `x` 限制在 `[a, b]` 区间 |
| `m` | 用于判断“是否在动”的阈值 |

随后把满足 `v_t > m` 的时刻记为 moving，并要求至少连续 `3` 个 moving 点才算真正进入活跃段。最后保留活跃段附近少量上下文边界。

这一步的作用是去掉演示前后的长静止段，否则模型会学到大量“保持不动”的监督样本，影响有效动作学习。

### 4.5 平滑 `smooth_traj`

轨迹平滑采用 Savitzky-Golay 滤波。它的核心思想不是简单平均，而是在局部滑动窗口内拟合低阶多项式，再取中心点的拟合值，从而在降噪的同时尽量保留曲线形状。

代码里：

1. 窗口长度最大为 `11`，且必须是奇数。
2. 窗口较大时使用三阶多项式，否则使用二阶多项式。

这一步比普通移动平均更适合关节轨迹，因为它对局部几何形状的保真度更好。

### 4.6 HDF5 导出 `build_outputs`

清洗后的每条轨迹 `traj` 会被转换为：

```text
observations = traj[:-1]
actions      = traj[1:]
```

最终 HDF5 中包含这些键：

| 键名 | 形状 | 含义 |
| --- | --- | --- |
| `observations` | `[N, 16]` | 当前关节位置 |
| `actions` | `[N, 16]` | 下一时刻关节位置 |
| `episode_ends` | `[E]` | 每条轨迹在扁平化数组中的结束下标 |
| `obs_mean` | `[16]` | 观测均值 |
| `obs_std` | `[16]` | 观测标准差 |
| `act_min` | `[16]` | 动作最小值 |
| `act_max` | `[16]` | 动作最大值 |

这里：

| 符号 | 含义 |
| --- | --- |
| `N` | 所有轨迹拼接后的总样本数 |
| `E` | 轨迹数量 |

这些统计量不是附属信息，而是训练与推理过程中归一化/反归一化的必要参数。

## 5. 数据集封装 `bc_train.py::ChopstickACTDataset`

### 5.1 观测归一化

观测采用标准分数归一化：

```text
o_hat = (o - mu_o) / sigma_o
```

其中：

| 符号 | 含义 |
| --- | --- |
| `o` | 原始观测 |
| `mu_o` | 数据集观测均值 `obs_mean` |
| `sigma_o` | 数据集观测标准差 `obs_std` |


| `o_hat` | 归一化后的观测 |

代码里额外加了 `1e-6` 防止除零。

### 5.2 动作缩放到 `[-1, 1]`

动作不是 z-score，而是 min-max 线性缩放到 `[-1, 1]`：

```text
s = max(a_max - a_min, 1e-6)
a_hat = 2 * (a - a_min) / s - 1
```

其中：

| 符号 | 含义 |
| --- | --- |
| `a` | 原始动作 |
| `a_min` | 数据集动作最小值 |
| `a_max` | 数据集动作最大值 |
| `s` | 动作尺度 |
| `a_hat` | 归一化后的动作 |

这样设计的直接原因是 `ACTTransformerDecoder` 的输出头最后一层是 `Tanh()`，其输出天然落在 `[-1, 1]`。如果训练目标不做同样的范围对齐，解码器输出就会和监督目标空间不匹配。

对应的反归一化公式在 `ACTPolicy.denormalize_actions` 中实现：

```text
a = 0.5 * (a_hat + 1) * (a_max - a_min) + a_min
```

### 5.3 episode-aware chunk 构造

这是当前实现里最关键的数据工程细节之一。

对位于某条轨迹中局部索引 `i` 的样本，若 chunk 长度是 `K`，则构造：

```text
A_i = [a_i, a_{i+1}, ..., a_{min(i+K-1, L-1)}]
```

其中：

| 符号 | 含义 |
| --- | --- |
| `L` | 当前轨迹的动作长度 |
| `K` | chunk 长度，即 `chunk_size` |

如果 `i+K-1 >= L`，剩余位置用该轨迹最后一个动作重复填充。这样做的结果是：

1. 每个观测都能对应固定长度监督张量。
2. 不会跨 episode 泄漏未来信息。
3. 轨迹尾部样本仍可参与训练。

## 6. 模型结构 `model.py`

## 6.1 这是一个向量条件的 ACT，而不是图像 ACT

原始 ACT 往往用视觉编码器提取图像特征，再预测动作块。这里没有视觉主干，条件输入只有一个低维向量 `obs`。因此，这个实现本质上是：

```text
低维状态条件 + CVAE + Transformer Decoder + chunk-level 动作回归
```

从模仿学习视角看，它仍然是 BC，因为训练信号完全来自专家数据，没有价值函数，也没有策略梯度。

### 6.2 位置编码 `SinusoidalPositionEncoding`

Transformer 本身不感知序列位置，因此代码使用了正弦位置编码：

```text
PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
```

其中：

| 符号 | 含义 |
| --- | --- |
| `pos` | 序列位置索引 |
| `i` | 特征维度的一半索引 |
| `d_model` | Transformer 隐表示维度 |

位置编码的作用是把“第几个动作 token”注入表示空间，否则模型只能看到一堆无序向量。

### 6.3 编码器 `CVAEEncoder`

编码器学习的是近似后验分布：

```text
q_phi(z | o, A)
```

其中：

| 符号 | 含义 |
| --- | --- |
| `phi` | 编码器参数 |
| `z` | 潜变量 |
| `o` | 当前观测 |
| `A` | 未来动作块 |

具体实现如下。

第一步，把动作序列投影到 Transformer 维度：

```text
e_t = W_a a_t + b_a
```

把观测投影后加到一个可学习的 `CLS token` 上：

```text
c_0 = cls + (W_o o + b_o)
```

然后拼接成输入序列：

```text
[c_0, e_0, e_1, ..., e_{K-1}]
```

经过 Transformer Encoder 后，取第一个 token 的输出 `h_cls`，再映射到高斯分布参数：

```text
mu     = W_mu h_cls + b_mu
logvar = W_lv h_cls + b_lv
```

这里：

| 符号 | 含义 |
| --- | --- |
| `mu` | 潜变量高斯分布的均值向量 |
| `logvar` | 对数方差向量，即 `log(sigma^2)` |
| `h_cls` | 编码后的全局摘要表示 |

`CLS token` 的含义是一个专门用于聚合全序列信息的查询位，它不对应真实动作，而是一个“汇总槽位”。

### 6.4 重参数化 `reparameterize`

训练时不直接取 `z = mu`，而是通过重参数化技巧采样：

```text
sigma = exp(0.5 * logvar)
eps   ~ N(0, I)
z     = mu + sigma ⊙ eps
```

其中：

| 符号 | 含义 |
| --- | --- |
| `sigma` | 标准差向量 |
| `eps` | 标准正态噪声 |
| `⊙` | 逐元素乘法 |
| `I` | 单位协方差矩阵 |

这一步的意义是把随机采样改写为“确定性映射 + 外部噪声”，从而允许梯度穿过采样过程反向传播到 `mu` 和 `logvar`。

### 6.5 解码器 `ACTTransformerDecoder`

解码器学习条件生成模型：

```text
p_theta(A | o, z)
```

代码没有采用自回归逐步生成，而是一次性并行输出整个 chunk。

第一步，构造 memory token：

```text
m_obs = W_obs o + b_obs
m_z   = W_z z + b_z
memory = [m_obs, m_z]
```

第二步，为每个未来时间步准备一个可学习 query：

```text
q_0, q_1, ..., q_{K-1}
```

这些 query 经位置编码后送入 Transformer Decoder，和 `memory` 做交叉注意力，输出每个时间步的隐表示，再经 MLP + `Tanh` 得到预测动作：

```text
decoded_t = TransformerDecoder(query_t, memory)
a_hat_t   = tanh(MLP(decoded_t))
```

这里的核心直觉是：

1. `obs token` 提供当前状态条件。
2. `z token` 提供“未来动作模式”的潜在信息。
3. `query token` 表示“我要第几个未来动作”。

### 6.6 Transformer 的基础公式

这一实现的编码器和解码器底层都依赖多头注意力。单头注意力的标准形式是：

```text
Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
```

其中：

| 符号 | 含义 |
| --- | --- |
| `Q` | Query 矩阵 |
| `K` | Key 矩阵 |
| `V` | Value 矩阵 |
| `d_k` | Key 向量维度 |

它的作用是根据 query 和 key 的相似性，对 value 做加权聚合。对本模型而言，这意味着：

1. 编码器可以建模 chunk 内部不同动作之间的关联。
2. 解码器可以让每个未来时间步有条件地读取 `obs` 和 `z` 所携带的信息。

## 7. 损失函数与训练目标

`ACTPolicy.compute_loss` 中的总损失是：

```text
L = L_recon + beta * L_KL
```

其中 `beta = kl_weight`。

### 7.1 重建损失

代码使用的是逐元素 L1 损失：

```text
L_recon = mean(|A_hat - A|)
```

其中：

| 符号 | 含义 |
| --- | --- |
| `A_hat` | 预测动作块 |
| `A` | 专家动作块 |
| `mean` | 对 batch、时间维、动作维共同取平均 |

L1 相比 MSE 对离群点更鲁棒，因此更适合含少量残余噪声的示教数据。

### 7.2 KL 散度损失

代码使用对角高斯到标准正态的 KL：

```text
L_KL = -0.5 * mean(1 + logvar - mu^2 - exp(logvar))
```

它对应的是：

```text
KL(q_phi(z | o, A) || N(0, I))
```

其中：

| 符号 | 含义 |
| --- | --- |
| `q_phi(z | o, A)` | 编码器给出的近似后验 |
| `N(0, I)` | 零均值单位协方差的标准正态先验 |

KL 项的作用是把训练时的后验分布往一个简单先验上拉回去。这样推理时即使没有真实动作块可供编码，也可以直接令：

```text
z = 0
```

仍然得到合理的输出。这正是 `ACTPolicy.forward` 在推理路径中的做法。

### 7.3 为什么需要 CVAE 潜变量

对于模仿学习，给定同一状态，专家未来动作可能并不唯一。尤其在接触操作或精细操纵任务中，存在多种近似合理的未来微动作模式。CVAE 的潜变量 `z` 用来承载这种“条件多样性”。

在当前实现里，推理阶段用的是固定 `z = 0`，因此部署时表现为确定性策略；但训练阶段引入 `z` 和 KL 正则，仍然能帮助模型学习更平滑、更结构化的未来动作分布，而不是把所有模式硬压成单一点估计。

## 8. 训练流程 `bc_train.py`

训练主函数是 `bc_train.py::train`。其逻辑可以分成以下步骤。

### 8.1 配置来源

Hydra 配置文件是：

```text
source/hand/config/learning/bc.yaml
```

当前默认关键超参数包括：

| 超参数 | 默认值 |
| --- | --- |
| `obs_dim` | `16` |
| `action_dim` | `16` |
| `chunk_size` | `20` |
| `latent_dim` | `32` |
| `d_model` | `256` |
| `nhead` | `8` |
| `num_encoder_layers` | `4` |
| `num_decoder_layers` | `4` |
| `dropout` | `0.1` |
| `kl_weight` | `10.0` |
| `batch_size` | `64` |
| `lr` | `1e-4` |
| `epochs` | `200` |

### 8.2 数据集与划分

`ChopstickACTDataset` 先读取 HDF5，再根据 `val_split` 做训练集/验证集划分。代码还会检查：

1. 数据集观测维度是否等于配置里的 `obs_dim`。
2. 数据集动作维度是否等于配置里的 `action_dim`。

这能及时防止“配置和数据不一致”的静默错误。

### 8.3 优化器

优化器是 `AdamW`：

```text
theta <- AdamW(theta, lr, weight_decay)
```

`weight_decay` 的作用是对参数范数做正则化，减少过拟合风险。

### 8.4 学习率调度

当前实现支持 warmup + cosine annealing。若 warmup epoch 数为 `E_w`，总 epoch 数为 `E`，则余弦阶段可以写成：

```text
lr(e) = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi * (e - E_w) / (E - E_w)))
```

其中：

| 符号 | 含义 |
| --- | --- |
| `e` | 当前 epoch |
| `lr_max` | 初始学习率 |
| `lr_min` | 最小学习率 |
| `E_w` | warmup 长度 |
| `E` | 总训练轮数 |

warmup 的作用是在训练初期缓慢增大学习率，降低 Transformer 在一开始出现梯度不稳定的风险。

### 8.5 训练 step

`train_one_epoch` 的单个 batch 逻辑是：

1. 把 `obs` 和 `actions` 移到设备。
2. 调用 `model.compute_loss(obs, actions)`。
3. `loss.backward()` 反向传播。
4. 用 `clip_grad_norm_` 做梯度裁剪。
5. `optimizer.step()` 更新参数。

梯度裁剪上限来自 `cfg.train.grad_clip`。它的作用是防止梯度爆炸，特别是在 Transformer 和 KL 项共同参与优化时，这一点是有价值的。

### 8.6 验证与保存

每个 epoch 后，`validate` 会统计：

1. `loss/total`
2. `loss/recon`
3. `loss/kl`

若验证总损失更优，则保存：

```text
weights/<timestamp>/seed_expert_best.pth
```

训练结束后还会保存：

```text
weights/<timestamp>/seed_expert.pth
weights/<timestamp>/normalizer_stats.npy
```

其中 `normalizer_stats.npy` 非常关键，因为推理时必须用它把原始观测变换到训练分布，并把网络输出还原回真实关节空间。
默认推理会优先自动选择 `weights/` 下最新时间戳目录中的权重和统计量。

## 9. 推理接口 `model.py`

### 9.1 训练路径与推理路径不同

`ACTPolicy.forward` 的行为分两种。

训练时传入 `actions`：

```text
(A_hat, mu, logvar) = forward(o, A)
```

推理时不传入 `actions`：

```text
(A_hat, None, None) = forward(o)
```

此时内部直接令：

```text
z = 0
```

因此，推理阶段不再经过编码器，而只使用解码器的“先验路径”。

### 9.2 推荐的推理调用顺序

如果输入是原始观测，应使用：

```text
obs_norm = model.normalize_obs(obs_raw)
chunk_real = model.predict_denormalized(obs_norm)
```

其中：

1. `normalize_obs` 负责把原始观测变为训练时的标准化空间。
2. `predict_denormalized` 负责输出真实量纲下的动作 chunk。

如果直接调用：

```text
model.predict(obs)
```

那么输入 `obs` 必须已经归一化，并且输出仍然是 `[-1, 1]` 空间中的归一化动作。

### 9.3 `get_expert_model` 的作用

`get_expert_model` 提供了一个全局单例加载接口，便于在环境或奖励函数中复用同一个专家模型实例，避免重复构造网络和重复加载 checkpoint。

它支持两类文件：

1. 直接保存的 `state_dict`。
2. 包含 `model` 键的完整 checkpoint。

此外，如果提供 `normalizer_stats_path`，还会顺带加载观测和动作统计量。

### 9.4 当前实现没有 temporal ensembling

需要特别指出：当前 `predict` 返回的是完整 chunk，但代码里没有实现 ACT 常见的 temporal ensembling，也没有自动把多个重叠 chunk 融合成单步控制量。

因此，下游系统需要自行决定如何消费输出，常见方式包括：

1. 只执行预测 chunk 的第一个动作。
2. 维护一个动作队列，依次执行 chunk。
3. 对多次重叠预测做时间集成。

如果在汇报中要强调工程现状，可以明确说：当前代码已经具备 chunk-level 预测能力，但尚未在本目录中实现 chunk 融合策略。

## 10. 这套 BC 模型的优点与局限

### 10.1 优点

1. 比单步 BC 更平滑，因为模型直接预测短时未来序列。
2. 利用 `episode_ends` 保护轨迹边界，避免错误监督。
3. 用 CVAE 潜变量约束未来动作分布，提高对多模态示教的建模能力。
4. 采用动作反归一化接口，便于后续与真实控制量或仿真 action space 对接。

### 10.2 局限

1. 当前输入只有低维关节位置，没有视觉信息。
2. 当前示教监督是“下一帧关节位置”，不是动态学一致的 torque policy。
3. 推理阶段固定 `z=0`，没有显式采样不同未来模式。
4. 本目录没有实现 temporal ensembling，因此 chunk 优势还没有被完全用满。
5. 当前训练配置只覆盖 `16` 维手部关节，与项目总的 `21` 自由度系统仍需接口对齐。

## 11. 汇报时可以直接使用的技术表述

如果你需要在项目汇报中简明说明这部分工作，可以直接使用下面这段：

```text
我们在离线示教数据上训练了一个 ACT 风格的行为克隆模型。它不是只回归单步动作，而是以当前 16 维手部关节状态为条件，一次性预测未来 20 步的关节目标序列。模型主体由一个条件 VAE 编码器和一个 Transformer 解码器组成。训练时，编码器从专家动作块中提取潜变量 z，并通过重建损失和 KL 散度联合优化；推理时则直接使用 z=0 的先验路径生成动作块。为了让模型输出和控制空间对齐，我们对观测做标准化、对动作做 [-1, 1] 归一化，并保存统计量用于推理时反归一化。数据侧还加入了异常跳变修复、静止段裁剪和 Savitzky-Golay 平滑，从而提高示教质量。
```

## 12. 运行方式

数据清洗：

```bash
python scripts/bctrain/clean_data.py
```

生成独立验证集：

```bash
python scripts/bctrain/make_validation_split.py
```

模型训练：

```bash
python scripts/bctrain/bc_train.py
```

离线验证：

```bash
python scripts/bctrain/eval_validation.py
```

单次推理：

```bash
python scripts/bctrain/run_inference.py
```

默认行为是读取 `validation/val_split.hdf5` 的第一条观测，自动加载最新权重，并输出预测的第一步关节目标位置。

默认训练配置位于：

```text
source/hand/config/learning/bc.yaml
```

## 13. 代码级阅读建议

如果要快速把代码吃透，建议按下面顺序阅读：

1. 先看 `clean_data.py::build_outputs`，理解监督信号到底是什么。
2. 再看 `bc_train.py::ChopstickACTDataset`，理解 chunk 是如何构造的。
3. 再看 `model.py::ACTPolicy.forward`，区分训练路径和推理路径。
4. 接着看 `model.py::CVAEEncoder` 和 `ACTTransformerDecoder`，理解潜变量和 chunk 解码。
5. 最后看 `bc_train.py::train`，理解优化、验证和 checkpoint 保存。

按这个顺序阅读，最容易把“数据定义 -> 模型结构 -> 损失函数 -> 训练流程”串成一个完整闭环。
