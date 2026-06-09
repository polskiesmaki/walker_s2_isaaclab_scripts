import sys
import os
import argparse
from isaaclab.app import AppLauncher

# 1. ODPALENIE ISAAC SIM (Musi być pierwsze)
parser = argparse.ArgumentParser(description="Isaac Sim as Virtual Robot")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# 2. TWÓJ PRECYZYJNY FIX ŚCIEŻEK DLA ROS 2 (Z pliku send_action.py)
venv_path = os.environ.get('VIRTUAL_ENV')
if venv_path:
    isaac_ros_path = os.path.join(venv_path, "lib/python3.11/site-packages/isaacsim/exts/isaacsim.ros2.bridge/humble/rclpy")
    if isaac_ros_path not in sys.path:
        sys.path.append(isaac_ros_path)
sys.path = [p for p in sys.path if 'python3.10' not in p]

# 3. IMPORTY FIZYKI I ROS 2
import torch
import numpy as np
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from mc_task_msgs.msg import JointCmd

# 4. WĘZEŁ ROS 2 DLA SYMULATORA (Nasłuchuje i Nadaje)
class VirtualRobotNode(Node):
    def __init__(self, joint_names):
        super().__init__('virtual_walker_sim')
        self.joint_names = joint_names
        self.current_efforts = np.zeros(len(joint_names))
        
        # NADAJNIK: Wysyła stany stawów do Twojego "Mózgu"
        self.state_pub = self.create_publisher(JointState, '/walker/joint_states', 10)
        
        # ODBIORNIK: Słucha komend od "Mózgu"
        self.cmd_sub = self.create_subscription(JointCmd, '/walker/joint_command', self.cmd_callback, 100)

    def cmd_callback(self, msg):
        # Sprawdzamy, czy nazwa pasuje (nawet jeśli Isaac dodaje ścieżki)
        target_name = msg.name
        
        if target_name in self.joint_names:
            idx = self.joint_names.index(target_name)
            self.current_efforts[idx] = msg.effort
            print(f"[SIM] OTRZYMAŁEM SIŁĘ! Staw: {target_name}, Siła: {msg.effort} Nm")
            
            

# 5. KONFIGURACJA ŚRODOWISKA ISAAC SIM
sim_cfg = sim_utils.SimulationCfg(dt=0.005, device="cpu")
sim = sim_utils.SimulationContext(sim_cfg)
sim.set_camera_view(eye=[2.5, 2.5, 2.5], target=[0.0, 0.0, 1.0])
sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
sim_utils.DomeLightCfg(intensity=3000.0).func("/World/Light", sim_utils.DomeLightCfg())

robot_cfg = ArticulationCfg(
    prim_path="/World/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path="/home/rossmannwalker/walker_test/USD/export_usd/WalkerS2-Model-master/Collected_WalkerS2/test_head.usd",
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=True)
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.1),
        joint_pos={".*": 0.0},
    ),
    actuators={
        "all_joints": ImplicitActuatorCfg(
            joint_names_expr=[".*"], 
            stiffness=0.0,    # Zostawiamy na 0, niech będzie miękki
            damping=0.01,     # <-- ZMIANA: Poteżny amortyzator!
            effort_limit_sim=1000.0
        )
    }
)

robot = Articulation(cfg=robot_cfg)
sim.reset()

# 6. URUCHOMIENIE ROS 2
rclpy.init()
ros_node = VirtualRobotNode(robot.data.joint_names)
print("\n[OK] Isaac Sim Czeka na komendy ROS 2...")

# 7. GŁÓWNA PĘTLA SYMULACJI
step_count = 0 # Nasz własny licznik

while simulation_app.is_running():
    # Odśwież ROS 2 (DAJEMY 1 MILISEKUNDĘ CZASU DLA SIECI)
    rclpy.spin_once(ros_node, timeout_sec=0.001)

    # Odczytaj aktualne kąty z fizyki
    q_isaac = robot.data.joint_pos[0].cpu().numpy()
    
    # Wyślij kąty do ROS 2
    js_msg = JointState()
    js_msg.header.stamp = ros_node.get_clock().now().to_msg()
    js_msg.name = robot.data.joint_names
    js_msg.position = q_isaac.tolist()
    # Puste listy dla bezpieczeństwa standardu wiadomości
    js_msg.velocity = []
    js_msg.effort = [] 
    
    ros_node.state_pub.publish(js_msg)

    # Migacz kontrolny w oknie Isaac Sim
    if step_count % 100 == 0:
        print("[SIM] Pakiet wyslany w eter...", end="\r")

    # Wprowadź siły odebrane z ROS 2 do fizyki Isaac Sim
    efforts = torch.tensor(ros_node.current_efforts, dtype=torch.float32, device=robot.device).unsqueeze(0)
    robot.set_joint_effort_target(efforts)
    robot.write_data_to_sim()
    
    sim.step() # <--- Krok fizyki (robot spada)
    
    # DODAJ TĘ LINIJKĘ: Odmrożenie oczu! (Aktualizacja danych w Pythonie)
    robot.update(sim_cfg.dt)
    
    step_count += 1
    
# Sprzątanie
ros_node.destroy_node()
rclpy.shutdown()
simulation_app.close()
