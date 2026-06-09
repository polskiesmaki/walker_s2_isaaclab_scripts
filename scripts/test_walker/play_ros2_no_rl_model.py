import sys
import os

# ===================================================================
# --- SUPER MAGICZNY FIX (MUSI BYĆ NA SAMEJ GÓRZE PLIKU!) ---
# ===================================================================
sys.path = [p for p in sys.path if 'python3.10' not in p]
if 'PYTHONPATH' in os.environ:
    paths = os.environ['PYTHONPATH'].split(':')
    os.environ['PYTHONPATH'] = ':'.join([p for p in paths if 'python3.10' not in p])

os.environ['ROS_DISTRO'] = 'humble'
os.environ['RMW_IMPLEMENTATION'] = 'rmw_fastrtps_cpp'
import glob
sys.path.extend(glob.glob('/home/rossmannwalker/walker_ws_ros2/install_isaac/*/lib/python3.11/site-packages'))
import argparse

# ===================================================================
# 1. INICJALIZACJA ISAAC LAB
# ===================================================================
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser("Odtwarzanie Walkera S2 w trybie czystego USD przez ROS 2")
parser.add_argument("--num_envs", type=int, default=1, help="Do testów ROS 2 używamy 1 robota")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Włączenie mostu ROS 2
import omni.kit.app
ext_manager = omni.kit.app.get_app().get_extension_manager()
ext_manager.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)
simulation_app.update()

# ===================================================================
# 2. IMPORTY ROS 2
# ===================================================================
import rclpy
from rclpy.node import Node
from mc_state_msgs.msg import RobotState
from mc_task_msgs.msg import JointCmd
from sensor_msgs.msg import JointState

# ===================================================================
# 3. IMPORTY ISAAC LAB & TORCH (Wyrzuciliśmy importy RL!)
# ===================================================================
import torch
from isaaclab.envs import ManagerBasedRLEnv
from walker_env_cfg import WalkerEnvCfg

# ===================================================================
# 4. KLASA WĘZŁA ROS 2
# ===================================================================
class WalkerROS2Bridge(Node):
    def __init__(self):
        super().__init__('isaac_walker_bridge')
        self.state_pub = self.create_publisher(RobotState, '/walker/state', 10)
        # Zwiększony bufor do 100
        self.cmd_sub = self.create_subscription(JointCmd, '/walker/cmd/joint', self.cmd_callback, 100)
        
        # SŁOWNIK zamiast jednej zmiennej! Pamięta cel dla każdego stawu osobno
        self.joint_targets = {} 
        self.get_logger().info("Most ROS 2 aktywny w trybie bezpośrednim USD!")

    def cmd_callback(self, msg):
        # Aktualizuje pozycję dla KONKRETNEGO stawu
        self.joint_targets[msg.name] = msg.position

# ===================================================================
# 5. PĘTLA SYMULACJI (Czyste USD)
# ===================================================================
def main():
    rclpy.init()
    ros_bridge = WalkerROS2Bridge()

    env_cfg = WalkerEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env = ManagerBasedRLEnv(cfg=env_cfg)
    
    robot = env.scene["robot"]
    joint_names = robot.data.joint_names

    current_targets = robot.data.default_joint_pos.clone()
    
    env.sim.reset()
    robot.update(env.sim.get_physics_dt())
    initial_root_state = robot.data.root_state_w.clone()

    print("\n[INFO] Robot zamrożony w miejscu. Sterowanie bezpośrednio w radianach.")

    while simulation_app.is_running():
        # 1. Obsługa subskrypcji ROS 2
        # MoveIt wypluwa 30 stawów na raz, więc "kręcimy" pętlą 50 razy, 
        # żeby odebrać wszystkie wiadomości z jednej klatki!
        for _ in range(50):
            rclpy.spin_once(ros_bridge, timeout_sec=0.0)
        
        # 2. Publikacja stanu stawów do ROS 2
        state_msg = RobotState()
        state_msg.joint_states = JointState()
        state_msg.joint_states.name = joint_names
        state_msg.joint_states.position = robot.data.joint_pos[0].cpu().numpy().tolist()
        ros_bridge.state_pub.publish(state_msg)

        # 3. Jeśli w słowniku są jakieś pakiety od MoveIta, aktualizujemy tensor
        if ros_bridge.joint_targets:
            for joint_name, position in ros_bridge.joint_targets.items():
                if joint_name in joint_names:
                    joint_idx = joint_names.index(joint_name)
                    current_targets[0, joint_idx] = position
            # Po naniesieniu na tensor, czyścimy słownik
            ros_bridge.joint_targets.clear()

        # 4. ZAMROŻENIE ROBOTA w miejscu
        robot.write_root_state_to_sim(initial_root_state)
        
        # 5. Wysłanie wyliczonych pozycji prosto do silników
        robot.set_joint_position_target(current_targets)
        
        # 6. Krok fizyki
        env.sim.step(render=True)
        
        # 7. Update
        robot.update(env.sim.get_physics_dt())

    ros_bridge.destroy_node()
    rclpy.shutdown()
    env.close()

if __name__ == "__main__":
    main()
    simulation_app.close()
