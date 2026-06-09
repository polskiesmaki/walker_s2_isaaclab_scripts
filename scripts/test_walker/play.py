import argparse
import os
import importlib.metadata

# 1. INICJALIZACJA - zawsze na samej górze, bezwzględnie!
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser("Odtwarzanie wyuczonego Walkera S2")
parser.add_argument("--num_envs", type=int, default=1, help="Liczba robotów do sterowania (1 jest najlepsza)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# 2. IMPORTY
import torch
from isaaclab.envs import ManagerBasedRLEnv
from walker_env_cfg import WalkerEnvCfg
from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab.utils import configclass

from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlPpoActorCriticCfg
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

# 3. Kopiujemy konfigurację PPO z train.py, aby NIE IMPORTOWAĆ samego pliku train.py!
@configclass
class WalkerPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "walker_s2_locomotion"
    empirical_normalization = False
    
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0, 
        actor_hidden_dims=[512,256,128],  
        critic_hidden_dims=[512,256,128], 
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

def main():
    # Inicjalizacja dla 1 robota
    env_cfg = WalkerEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    
    # POPRAWKA 1: Wyłączamy automatyczne losowanie komend, ustawiając czas na nieskończoność.
    # Dzięki temu system nigdy sam nie nadpisze poleceń z Twojej klawiatury.
    env_cfg.commands.base_velocity.resampling_time_range = (100000.0, 100000.0)
    
    env = ManagerBasedRLEnv(cfg=env_cfg)
    env_wrapper = RslRlVecEnvWrapper(env)
    
    runner_cfg = WalkerPPORunnerCfg()
    runner_cfg.resume = True
    
    installed_version = importlib.metadata.version("rsl-rl-lib")
    runner_cfg = handle_deprecated_rsl_rl_cfg(runner_cfg, installed_version)
    
    # Budowa prawidłowej ścieżki (tam, gdzie zapisywały się logi TensorBoard)
    log_root_path = os.path.abspath("logs/rsl_rl/walker")
    
    # Omijamy wadliwą funkcję przeszukującą i wskazujemy Twój plik bezpośrednio!
    resume_path = os.path.join(log_root_path, "model_1499.pt")
    print(f"\n[INFO] Znaleziono wytrenowany model robota w: {resume_path}\n")
    
    # Załadowanie "mózgu" (sieci)
    runner = OnPolicyRunner(env_wrapper, runner_cfg.to_dict(), log_dir=log_root_path, device=env.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.device)
    
    # Inicjalizacja Klawiatury (wymaga Se2KeyboardCfg)
    teleop_interface = Se2Keyboard(cfg=Se2KeyboardCfg(
        v_x_sensitivity=0.8,
        v_y_sensitivity=0.4,
        omega_z_sensitivity=1.0
    ))
    
    obs, _ = env_wrapper.reset()
    
    print("\n" + "="*50)
    print(" GOTOWY DO STEROWANIA!")
    print(" Kliknij w czarne okno renderera Isaac Sim, by złapać focus.")
    print(" STEROWANIE:")
    print("   Numpad 8 / Strzałka w GÓRĘ  : Do przodu")
    print("   Numpad 2 / Strzałka w DÓŁ   : Do tyłu")
    print("   Numpad 4 / Strzałka w LEWO  : Krok w lewo")
    print("   Numpad 6 / Strzałka w PRAWO : Krok w prawo")
    print("   Numpad 7 / Z                : Obrót w lewo")
    print("   Numpad 9 / X                : Obrót w prawo")
    print("   L                           : Zatrzymaj wektory komend")
    print("="*50 + "\n")

    # Główna pętla podpięta pod symulator
    while simulation_app.is_running():
        with torch.inference_mode():
            # 1. Zczytaj klawisze i dopasuj do tensora (unsqueeze dla 1 robota)
            keyboard_command = teleop_interface.advance().unsqueeze(0).to(env.device)
            
            # 2. POPRAWKA 2: Bezpośrednie wstrzyknięcie komendy do bufora wektora prędkości.
            env.command_manager.get_term("base_velocity").command[:] = keyboard_command
            
            # 3. Sieć neuronowa przelicza akcję na podstawie zadanego kierunku
            actions = policy(obs)
            
            # 4. Wykonaj skurcz serwomotorów
            obs, _, _, _ = env_wrapper.step(actions)

    env_wrapper.close()

if __name__ == "__main__":
    main()
    simulation_app.close()
