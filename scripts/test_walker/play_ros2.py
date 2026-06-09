import sys
import os

# ===================================================================
# --- SUPER MAGICZNY FIX (MUSI BYĆ NA SAMEJ GÓRZE PLIKU!) ---
# Czyścimy środowisko z systemowego Pythona 3.10 ZANIM Isaac Lab
# w ogóle zacznie się ładować. Dodajemy też wymogi środowiskowe Nvidii.
# ===================================================================
sys.path = [p for p in sys.path if 'python3.10' not in p]
if 'PYTHONPATH' in os.environ:
    paths = os.environ['PYTHONPATH'].split(':')
    os.environ['PYTHONPATH'] = ':'.join([p for p in paths if 'python3.10' not in p])

os.environ['ROS_DISTRO'] = 'humble'
os.environ['RMW_IMPLEMENTATION'] = 'rmw_fastrtps_cpp'
import glob
# Na twardo doklejamy ścieżki do wczorajszych paczek 3.11 dla Isaac Sima
sys.path.extend(glob.glob('/home/rossmannwalker/walker_ws_ros2/install_isaac/*/lib/python3.11/site-packages'))
import argparse
import importlib.metadata

# ===================================================================
# 1. INICJALIZACJA ISAAC LAB
# ===================================================================
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser("Odtwarzanie Walkera S2 z mostem ROS 2")
parser.add_argument("--num_envs", type=int, default=1, help="Do testów ROS 2 używamy 1 robota")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ===================================================================
# --- WŁĄCZENIE WBUDOWANEGO MOSTU ROS 2 NVIDII ---
# Używamy nowej, zaktualizowanej nazwy wtyczki dla Isaac Sim 4.x
# ===================================================================
import omni.kit.app
ext_manager = omni.kit.app.get_app().get_extension_manager()
ext_manager.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)

# Dajemy symulacji chwilę na przetrawienie wtyczki
simulation_app.update()

# ===================================================================
# 2. IMPORTY ROS 2 (Teraz bezpiecznie załaduje rclpy Nvidii 3.11)
# ===================================================================
import rclpy
from rclpy.node import Node
from mc_state_msgs.msg import RobotState
from mc_task_msgs.msg import JointCmd
from sensor_msgs.msg import JointState

# ===================================================================
# 3. IMPORTY ISAAC LAB & TORCH
# ===================================================================
import torch
from isaaclab.envs import ManagerBasedRLEnv
from walker_env_cfg import WalkerEnvCfg
from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg
from isaaclab.utils import configclass

from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlPpoActorCriticCfg
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

# ===================================================================
# 4. KLASA WĘZŁA ROS 2 (Zintegrowana z Isaac)
# ===================================================================
class WalkerROS2Bridge(Node):
    def __init__(self):
        super().__init__('isaac_walker_bridge')
        self.state_pub = self.create_publisher(RobotState, '/walker/state', 10)
        
        # FIX: Kolejka powiększona do 100!
        self.cmd_sub = self.create_subscription(JointCmd, '/walker/cmd/joint', self.cmd_callback, 100)
        
        # FIX: Zbieramy komendy do słownika
        self.joint_targets = {}
        self.get_logger().info("Most ROS 2 aktywny! Nasłuchuję na /walker/cmd/joint")

    def cmd_callback(self, msg):
        # Każdy z 30 stawów nadpisze swój własny klucz w ułamku sekundy
        self.joint_targets[msg.name] = msg
        
# ===================================================================
# 5. KONFIGURACJA PPO (Zgodna z Twoim train.py)
# ===================================================================
@configclass
class WalkerPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "walker_s2_locomotion"
    empirical_normalization = False
    
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0, 
        actor_hidden_dims=[512, 256, 128],  
        critic_hidden_dims=[512, 256, 128], 
        activation="elu",
    )
    
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01, 
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

# ===================================================================
# 6. GŁÓWNA PĘTLA
# ===================================================================
def main():
    # Inicjalizacja ROS 2
    rclpy.init()
    ros_bridge = WalkerROS2Bridge()

    env_cfg = WalkerEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.commands.base_velocity.resampling_time_range = (100000.0, 100000.0)
    
    env = ManagerBasedRLEnv(cfg=env_cfg)
    env_wrapper = RslRlVecEnvWrapper(env)
    
    runner_cfg = WalkerPPORunnerCfg()
    runner_cfg.resume = True
    installed_version = importlib.metadata.version("rsl-rl-lib")
    runner_cfg = handle_deprecated_rsl_rl_cfg(runner_cfg, installed_version)
    
    log_root_path = os.path.abspath("logs/rsl_rl/walker")
    resume_path = os.path.join(log_root_path, "model_1499.pt")
    
    runner = OnPolicyRunner(env_wrapper, runner_cfg.to_dict(), log_dir=log_root_path, device=env.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.device)
    
    teleop_interface = Se2Keyboard(cfg=Se2KeyboardCfg(v_x_sensitivity=0.8, v_y_sensitivity=0.4, omega_z_sensitivity=1.0))
    
    obs, _ = env_wrapper.reset()
    
    # Pobieramy obiekt robota, aby mieć dostęp do nazw stawów i ich indeksów
    robot = env.scene["robot"]
    joint_names = robot.data.joint_names
    action_scale = env_cfg.actions.joint_position.scale # W Twoim configu to 0.5!

    default_joint_pos = robot.data.default_joint_pos[0].cpu().numpy()
    teleop_targets = {}
    print("\n[INFO] Symulacja i most ROS 2 połączone. Możesz sterować lub wysyłać wiadomości!\n")

    while simulation_app.is_running():
        with torch.inference_mode():
            # 1. OBSŁUGA ROS 2 (Kręcimy pętlą 50 razy, żeby odebrać całą paczkę 30 stawów!)
            for _ in range(50):
                rclpy.spin_once(ros_bridge, timeout_sec=0.0)
            
            # (Opcjonalnie) PUBLIKACJA STANU ROBOTA
            # Tworzymy wiadomość RobotState i wysyłamy aktualne pozycje stawów
            state_msg = RobotState()
            state_msg.joint_states = JointState()
            state_msg.joint_states.name = joint_names
            # Odczyt z GPU (tensora), konwersja na CPU i listę Pythona
            state_msg.joint_states.position = robot.data.joint_pos[0].cpu().numpy().tolist()
            ros_bridge.state_pub.publish(state_msg)

            # 2. STANDARDOWE STEROWANIE KLAWIATURĄ
            keyboard_command = teleop_interface.advance().unsqueeze(0).to(env.device)
            env.command_manager.get_term("base_velocity").command[:] = keyboard_command
            
            # 3. MÓZG RL WYLICZA AKCJE (dla wszystkich stawów)
            actions = policy(obs)
            
            # 4. HIJACKING (NADRPISANIE) Z ROS 2
            if ros_bridge.joint_targets:
                # AKTUALIZACJA: Zapisujemy nowe komendy do trwałej pamięci!
                for joint_name, cmd in ros_bridge.joint_targets.items():
                    teleop_targets[joint_name] = cmd.position
                
                # Teraz możemy bezpiecznie wyczyścić bufor nasłuchu mostu
                ros_bridge.joint_targets.clear()

            # ZAWSZE aplikujemy pozycje z trwałej pamięci, co każdą klatkę
            if teleop_targets:
                for joint_name, target_pos in teleop_targets.items():
                    if joint_name in joint_names:
                        joint_idx = joint_names.index(joint_name)
                        base_pos = default_joint_pos[joint_idx]
                        
                        # Przeliczamy i zamrażamy akcję
                        new_action = (target_pos - base_pos) / action_scale
                        actions[0, joint_idx] = new_action

            # 5. KROK SYMULACJI
            obs, _, _, _ = env_wrapper.step(actions)
            
    # Sprzątanie
    ros_bridge.destroy_node()
    rclpy.shutdown()
    env_wrapper.close()

if __name__ == "__main__":
    main()
    simulation_app.close()
