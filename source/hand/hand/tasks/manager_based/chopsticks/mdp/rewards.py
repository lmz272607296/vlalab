import torch
from typing import TYPE_CHECKING
from hand.expert.model import get_expert_model

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def expert_matching_reward(env: "ManagerBasedRLEnv", weight: float) -> torch.Tensor:
    """计算当前 RL 动作与 BC 专家建议动作的相似度奖励"""
    # 1. 获取当前观测 (需要与 BC 训练时的观测维度对齐)
    # 注意：这里我们只取前 21 维（关节角度）作为种子模型的输入
    obs = env.observation_manager.compute_group("policy")[:, :21]
    
    # 2. 获取专家建议
    expert_model = get_expert_model() 
    if expert_model is None:
        return torch.zeros(env.num_envs, device=env.device)
        
    with torch.no_grad():
        expert_action = expert_model(obs)
    
    # 3. 计算 MSE 距离并转化为奖励
    current_action = env.action_manager.action
    mse = torch.mean((current_action - expert_action) ** 2, dim=-1)
    return weight * torch.exp(-2.0 * mse) # 使用指数奖励使收敛更平滑

def chopsticks_proximity_reward(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """筷子尖端靠近物体的奖励（基于上帝视角/特权信息）"""
    # 这里通过场景实体获取位姿
    obj_pos = env.scene["target_object"].data.root_pos_w
    c1_pos = env.scene["chopstick_1"].data.root_pos_w
    c2_pos = env.scene["chopstick_2"].data.root_pos_w
    
    dist_1 = torch.norm(obj_pos - c1_pos, dim=-1)
    dist_2 = torch.norm(obj_pos - c2_pos, dim=-1)
    return -(dist_1 + dist_2)