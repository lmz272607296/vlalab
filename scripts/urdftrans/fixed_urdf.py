# scripts/import_asset_demo.py

import argparse
import os
import traceback
# 1. 启动 Omniverse App (使用新版命名空间 isaaclab)
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Convert URDF to USD and load into Isaac Lab Scene.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# --- App 启动后，导入核心库 (同样全部使用 isaaclab 命名空间) ---
import isaaclab.sim as sim_utils
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.assets import RigidObjectCfg, AssetBaseCfg  # 【修改点】：将 ArticulationCfg 替换为 RigidObjectCfg
from isaaclab.utils import configclass

def main():
    # 2. 动态获取资产的绝对路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    assets_dir = os.path.abspath(os.path.join(script_dir, "..", "source", "hand", "assets"))
    
    urdf_file_path = os.path.join(assets_dir,"urdf", "chopstick.urdf")
    usd_output_dir = os.path.join(assets_dir, "usd","chopstick")

    # 简单拦截，防止因未放置 URDF 而报错
    if not os.path.exists(urdf_file_path):
        print(f"\n[警告] 找不到 URDF 文件: {urdf_file_path}")
        print("请放入你的 URDF 文件后重试！\n")
        return

    print(f"开始加载 URDF: {urdf_file_path}")

    # 3. 配置并执行 URDF 转 USD
    urdf_cfg = UrdfConverterCfg(
        asset_path=urdf_file_path,
        usd_dir=usd_output_dir,
        make_instanceable=False,       
        fix_base=False,              # 【修改点 1】：必须设为 False，保证筷子是自由落体的刚体
        merge_fixed_joints=False,    
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=0.0,  
                damping=0.0     
            )
        )
    )
    
    # 初始化转换器，若 USD 不存在会自动生成
    urdf_converter = UrdfConverter(urdf_cfg)
    generated_usd_path = urdf_converter.usd_path
    print(f"URDF 已成功转换为 USD，文件保存在：{generated_usd_path}")

    # 4. 定义强化学习环境的交互场景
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
        
        # 【修改点 3】：使用 RigidObjectCfg 导入你的筷子 USD 作为自由刚体测试
        chopstick_test = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/ChopstickTest",
            spawn=sim_utils.UsdFileCfg(
                usd_path=generated_usd_path,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(),
                collision_props=sim_utils.CollisionPropertiesCfg()
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.5)  # 离地 0.5 米高度，用于测试自由落体
            )
            # 【修改点 4】：删除了 actuators 字典，因为 RigidObjectCfg 没有也不需要这个属性
        )

    # 5. 初始化仿真上下文
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)

    # 6. 实例化场景 (触发批量生成环境)
    scene_cfg = RobotSceneCfg(num_envs=4, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)

    # 7. 重置并运行仿真
    sim.reset()
    sim.set_camera_view([2.5, 2.5, 2.5], [0.0, 0.0, 0.0])
    print("场景创建完毕，正在运行模拟... (在终端按 Ctrl+C 退出)")
    
    try:
        step_count = 0
        while simulation_app.is_running():
            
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
        # 在关闭 App 之前，强制打印完整的错误堆栈！
        print(f"\n{'='*50}")
        print("[致命错误] 运行中发生异常，导致程序中断：")
        traceback.print_exc() 
        print(f"{'='*50}\n")
    finally:
        print("正在关闭 Omniverse App...")
        simulation_app.close()