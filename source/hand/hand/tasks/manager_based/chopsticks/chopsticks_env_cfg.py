# source/hand/hand/tasks/manager_based/chopsticks/chopsticks_env_cfg.py

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.utils import configclass
from isaaclab.actuators import ImplicitActuatorCfg
import isaaclab.sim as sim_utils

# 导入 Isaac Lab 内置的管理器模块
import isaaclab.envs.mdp as mdp
from isaaclab.managers import SceneEntityCfg, RewardTermCfg, ActionTermCfg,ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg

@configclass
class ChopsticksSceneCfg(InteractiveSceneCfg):

    num_envs: int = 4096  # RL 训练时使用的环境数量
    env_spacing: float = 1.0

    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0)
    )
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg()
    )

    # 1. 机器人本体
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"/deltadisk/dachuang/robot_project/hand/source/hand/assets/usd/vlaarm/vlaarm.usd", # 请确保路径正确或使用绝对路径
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.3)),
        actuators={
            "all_joints": ImplicitActuatorCfg(
                joint_names_expr=[".*"], stiffness=400.0, damping=40.0
            )
        }
    )

    # 2. 独立建模的筷子资产 (使用 UsdFileCfg 替代之前的 CylinderCfg)
    chopstick_1 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Chopstick_1",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"/deltadisk/dachuang/robot_project/hand/source/hand/assets/usd/chopstick/chopstick.usd", # 【修改为你的筷子 USD 路径】
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            # physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.2)
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.05, 0.05, 0.15))
    )

    chopstick_2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Chopstick_2",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"/deltadisk/dachuang/robot_project/hand/source/hand/assets/usd/chopstick/chopstick.usd", # 【修改为你的筷子 USD 路径】
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            # physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.2)
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.05, -0.05, 0.15))
    )

    # 3. 目标抓取物
    target_object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/TargetObject",
        spawn=sim_utils.CuboidCfg(
            size=(0.03, 0.03, 0.03),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.02),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.2)
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.1, 0.0, 0.02))
    )

# =======================
# 管理器配置 (Actions, Obs, Rewards) 占位符
# =======================

@configclass
class ActionsCfg:
    """定义动作空间 (3.3 步骤)"""
    # 这里默认将网络输出 [-1, 1] 映射为机器人的关节目标位置
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.5
    )


@configclass
class ObservationsCfg:
    """定义特权状态空间 (3.2 步骤)"""
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        # 1. 关节位置
        joint_pos = ObservationTermCfg(
            func=mdp.joint_pos_rel, 
            scale=1.0  # 直接使用 scale 参数
        )
        # 2. 关节速度
        joint_vel = ObservationTermCfg(
            func=mdp.joint_vel_rel, 
            scale=0.1
        )
        # 【后续我们会在这里补充自定义函数：获取筷子位姿、物体位姿等上帝视角】
        
        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    # 将策略组分配给 RL
    policy: PolicyCfg = PolicyCfg()


from .mdp import rewards as custom_rewards # 导入刚才写的自定义奖励
@configclass
class RewardsCfg:
    # 1. 基础任务奖励
    alive_reward = RewardTermCfg(func=mdp.is_alive, weight=1.0)
    
    # 2. 耦合奖励：模仿种子模型 (阶段二到阶段三的桥梁)
    # 只有当你想进行引导训练时才开启这个权重
    expert_guide = RewardTermCfg(
        func=custom_rewards.expert_matching_reward, 
        weight=2.0, 
        params={"weight": 1.0}
    )

    # 3. 任务精细化奖励
    reach_object = RewardTermCfg(
        func=custom_rewards.chopsticks_proximity_reward,
        weight=10.0
    )
    
    # 惩罚项：防止筷子掉落
    terminating_penalty = RewardTermCfg(
        func=mdp.is_terminated,
        weight=-100.0
    )


@configclass
class TerminationsCfg:
    """定义回合终止条件 (3.5 步骤)"""
    # 基础条件：回合超时自动截断
    time_out = TerminationTermCfg(func=mdp.time_out)
    
    # 【后续可以补充：筷子掉落、物体掉出桌面的提前终止条件】

@configclass
class ChopsticksEnvCfg(ManagerBasedRLEnvCfg):
    """汇总所有配置的主环境 Config"""
    scene: ChopsticksSceneCfg = ChopsticksSceneCfg()
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    decimation: int = 4

    def __post_init__(self):
        # 极小的物理步长，开启全局 CCD (解决筷子穿模问题)
        self.sim.dt = 1 / 240.0
        self.sim.render_interval = 4
        self.sim.physx.enable_ccd = True
        self.sim.physx.bounce_threshold_velocity = 0.2
        
        # RL 回合长度控制
        self.episode_length_s = 5.0