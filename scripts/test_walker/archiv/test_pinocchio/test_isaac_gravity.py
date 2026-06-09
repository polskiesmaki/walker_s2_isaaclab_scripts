import argparse
from isaaclab.app import AppLauncher

# 1. Konfiguracja startowa
parser = argparse.ArgumentParser(description="Gravity Compensation Test")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import numpy as np
import pinocchio as pin
import math
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg

#ROS2
from isaaclab_ros2 import Ros2BridgeCfg # Upewnij się, że masz to rozszerzenie

# 2. Załaduj Pinocchio (Mózg fizyczny)
urdf_pfad = "/home/rossmannwalker/walker_test/URDF/s2.urdf"
pin_model = pin.buildModelFromUrdf(urdf_pfad)
pin_data = pin_model.createData()

# 3. Isaac Sim - Czysta konfiguracja na procesor (CPU) dla stabilności i myszki
sim_cfg = sim_utils.SimulationCfg(
    dt=0.005,      # 200 Hz
    device="cpu"
)
sim = sim_utils.SimulationContext(sim_cfg)
sim.set_camera_view(eye=[2.5, 2.5, 2.5], target=[0.0, 0.0, 1.0])
sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
sim_utils.DomeLightCfg(intensity=3000.0).func("/World/Light", sim_utils.DomeLightCfg())

# 4. Konfiguracja Robota
robot_cfg = ArticulationCfg(
    prim_path="/World/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path="/home/rossmannwalker/walker_test/USD/export_usd/WalkerS2-Model-master/Collected_WalkerS2/test_head.usd",
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            fix_root_link=True, # Robot wisi na wirtualnym stelażu
        )
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.1),
        joint_pos={".*": 0.0},
    ),
    actuators={
        "all_joints": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            stiffness=0.0, 
            damping=0.0,
            effort_limit_sim=1000.0, # Zmienione z effort_limit na effort_limit_sim
        )
    },
    extensions=[
        Ros2BridgeCfg(
            topic_name="/walker/joint_states",
            bridge_type="publish_joint_states",
        ),
        Ros2BridgeCfg(
            topic_name="/walker/joint_command",
            bridge_type="subscribe_joint_cmds",
            msg_type="mc_task_msgs/JointCmd", # Twoja wiadomość!
        ),
    ]
)

robot = Articulation(cfg=robot_cfg)
sim.reset()

# --- 5. TŁUMACZ (MAPOWANIE) - NAPRAWA BŁĘDU C++ BINDING ---
print("[INFO] Budowanie mapowania stawów...")
isaac_joint_names = robot.data.joint_names
isaac_to_pin_q = []
isaac_to_pin_v = []

for name in isaac_joint_names:
    # 1. Wyciągamy czystą nazwę
    czysta_nazwa = name.split('/')[-1]
    
    # 2. Sprawdzamy warianty nazwy używając bezpiecznej funkcji existJointName
    target_name = ""
    if pin_model.existJointName(czysta_nazwa):
        target_name = czysta_nazwa
    elif pin_model.existJointName(f"{czysta_nazwa}_joint"):
        target_name = f"{czysta_nazwa}_joint"

    # 3. Jeśli znaleźliśmy pasujący staw, pobieramy jego ID
    if target_name != "":
        joint_id = pin_model.getJointId(target_name)
        isaac_to_pin_q.append(pin_model.joints[joint_id].idx_q)
        isaac_to_pin_v.append(pin_model.joints[joint_id].idx_v)
    else:
        print(f"[UWAGA] Brak stawu '{czysta_nazwa}' w modelu Pinocchio!")
        isaac_to_pin_q.append(-1)
        isaac_to_pin_v.append(-1)
        
print("[INFO] Symulacja wystartowała!")

step_count = 0 # Nasz własny licznik kroków  

# 6. GŁÓWNA PĘTLA
while simulation_app.is_running():
    # Pobierz dane z Isaac
    q_isaac = robot.data.joint_pos[0].cpu().numpy()
    
    # Przygotuj wektor dla Pinocchio
    q_pin = np.zeros(pin_model.nq)
    for i, q_idx in enumerate(isaac_to_pin_q):
        if q_idx != -1:
            q_pin[q_idx] = q_isaac[i]
            
    v_pin = np.zeros(pin_model.nv)
    a_pin = np.zeros(pin_model.nv)
    
    # Oblicz siły kontrujące grawitację
    tau_gravity_pin = pin.rnea(pin_model, pin_data, q_pin, v_pin, a_pin)
    
    # Przetłumacz siły z powrotem na układ Isaac
    tau_isaac = np.zeros(len(isaac_joint_names))
    for i, v_idx in enumerate(isaac_to_pin_v):
        if v_idx != -1:
            tau_isaac[i] = tau_gravity_pin[v_idx]
            
    # Wyślij momenty do silników
    efforts = torch.tensor(tau_isaac, dtype=torch.float32, device=robot.device).unsqueeze(0)
    
    if step_count % 100 == 0:
        print(f"[DEBUG] Max Moment: {np.max(np.abs(tau_isaac)):.2f} Nm")

    robot.set_joint_effort_target(efforts)
    robot.write_data_to_sim()
    
    sim.step()
    step_count += 1 # <-- ZWIĘKSZAMY LICZNIK O 1

simulation_app.close()
