
import argparse
import os
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Convert URDF to USD and load into Isaac Lab Scene.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.utils import configclass
from isaaclab.actuators import ImplicitActuatorCfg
def main():

    script_dir = os.path.dirname(os.path.abspath(__file__))
    assets_dir = os.path.abspath(os.path.join(script_dir, "..", "source", "hand", "assets"))
    
    urdf_file_path = os.path.join(assets_dir, "leaphand","urdf", "chopstick.urdf")
    usd_output_dir = os.path.join(assets_dir, "chopstick", "usd")

    # 简单拦截，防止因未放置 URDF 而报错
    if not os.path.exists(urdf_file_path):
        print(f"\n[警告] 找不到 URDF 文件: {urdf_file_path}")
        print("请在 'source/hand/hand/assets/my_robot/' 下放入你的 my_robot.urdf 文件后重试！\n")
        return

    print(f"开始加载 URDF: {urdf_file_path}")

    urdf_cfg = UrdfConverterCfg(
        asset_path=urdf_file_path,
        usd_dir=usd_output_dir,
        make_instanceable=False,       # 对于 rl_games 环境，务必设为True以节约显存
        fix_base=True,                # 若为机械手/机械臂设为 True；移动底盘设为 False
        merge_fixed_joints=False,     
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=400.0,  # 刚度 (P参数)，决定抵抗偏离的力度
                damping=40.0      # 阻尼 (D参数)，决定运动时的阻力，防止震荡
            )
        )
    )
    
    # 初始化转换器，若 USD 不存在会自动生成
    urdf_converter = UrdfConverter(urdf_cfg)
    generated_usd_path = urdf_converter.usd_path
    print(f"URDF 已成功转换为 USD，文件保存在：{generated_usd_path}")


    @configclass
    class RobotSceneCfg(InteractiveSceneCfg):
        num_envs: int = 4              
        env_spacing: float = 2.0       
        
        # 添加环境光照
        dome_light = AssetBaseCfg(
            prim_path="/World/Light",
            spawn=sim_utils.DomeLightCfg(intensity=3000.0)
        )
        
        # 添加基础地面
        ground = AssetBaseCfg(
            prim_path="/World/defaultGroundPlane",
            spawn=sim_utils.GroundPlaneCfg()
        )
        
        # 导入你的机器人 USD
        robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=generated_usd_path,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(),
                collision_props=sim_utils.CollisionPropertiesCfg()
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.5)  # 离地 0.5 米高度
            ),
            # 【这是你需要补全的部分】
            actuators={
                "arm_joints": ImplicitActuatorCfg(
                    joint_names_expr=["joint.*"],  # 只匹配机械臂的关节 (joint1~joint6, joint8)
                    stiffness=400.0, 
                    damping=40.0, 
                ),
                "hand_joints": ImplicitActuatorCfg(
                    joint_names_expr=["hand.*"],   # 只匹配灵巧手关节 (hand0~hand15)
                    stiffness=5.0,                 # 手指质量极小，必须使用极小的刚度！
                    damping=0.5,                   # 相应的阻尼也要减小
                )
            }
            
        )

    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)


    scene_cfg = RobotSceneCfg(num_envs=4, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)


    sim.reset()
    sim.set_camera_view([2.5, 2.5, 2.5], [0.0, 0.0, 0.0])
    print("场景创建完毕，正在运行模拟... (在终端按 Ctrl+C 退出)")
    
    try:
        step_count = 0
        # 【修复点 3：使用 simulation_app.is_running() 替代 while True，允许安全关闭窗口】
        while simulation_app.is_running():
            
            # TODO: 未来在这里添加机器人的动作指令 (例如 robot.set_joint_position_target)
            
            scene.write_data_to_sim()
            sim.step()
            scene.update(dt=sim.get_physics_dt())
            
            # 每 100 步打印一次，证明程序没有死锁
            if step_count % 100 == 0:
                print(f"正在进行物理步进... 当前 Step: {step_count}")
            step_count += 1
            
    except KeyboardInterrupt:
        print("\n[提示] 接收到 Ctrl+C 信号，正在中断仿真循环...")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"\n{'='*50}")
        print("[致命错误] 运行中发生异常，导致程序中断：")
        traceback.print_exc() 
        print(f"{'='*50}\n")
    finally:
        print("正在关闭 Omniverse App...")
        simulation_app.close()