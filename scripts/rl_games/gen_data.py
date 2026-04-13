import h5py
import numpy as np
import os

def generate_dummy_expert_data(file_path="data/expert_demos.hdf5", num_trajectories=100, horizon=50):
    """
    生成模拟的灵巧手夹取数据
    - num_trajectories: 模拟多少个成功的夹取案例
    - horizon: 每个案例持续多少个步长 (Step)
    - obs_dim/action_dim: 21 (16手 + 5臂)
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    obs_dim = 21
    action_dim = 21
    total_samples = num_trajectories * horizon
    
    # 模拟平滑的专家动作（使用正弦波模拟关节往复运动，比纯随机数更接近真实物理轨迹）
    t = np.linspace(0, 4 * np.pi, total_samples)
    
    # 生成 observations: [Total_Samples, 21]
    # 我们让不同关节有不同的频率偏移，模拟复杂的协调动作
    obs = np.zeros((total_samples, obs_dim))
    for i in range(obs_dim):
        obs[:, i] = np.sin(t + i * 0.1) * 0.5 + np.random.normal(0, 0.05, total_samples)
    
    # 生成 actions: [Total_Samples, 21]
    # 在模仿学习中，Action 通常是 Observation 的下一帧或者是带微小偏移的目标值
    # 这里我们让 Action 等于 Observation 加上一点前馈项和噪声
    actions = np.roll(obs, -1, axis=0) # 模拟预测下一帧状态
    actions[-1, :] = actions[-2, :]   # 处理最后一帧边界
    actions += np.random.normal(0, 0.01, (total_samples, action_dim))
    
    # 限制在 [-1, 1] 范围内
    obs = np.clip(obs, -1, 1)
    actions = np.clip(actions, -1, 1)

    # 写入 HDF5
    with h5py.File(file_path, 'w') as f:
        f.create_dataset("observations", data=obs.astype(np.float32))
        f.create_dataset("actions", data=actions.astype(np.float32))
        
        # 记录一些元数据方便查看
        f.attrs["num_trajectories"] = num_trajectories
        f.attrs["obs_dim"] = obs_dim
        f.attrs["action_dim"] = action_dim
        
    print(f"✅ 成功生成伪数据: {file_path}")
    print(f"📊 数据维度: Obs {obs.shape}, Actions {actions.shape}")

if __name__ == "__main__":
    generate_dummy_expert_data()