import argparse
import sys
import importlib.metadata

# 1. ZAWSZE inicjalizuj AppLauncher przed importem Torch i Isaac Lab!
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser("Trening Walkera S2 za pomocą RSL-RL")
parser.add_argument("--num_envs", type=int, default=64, help="Liczba srodowisk")
parser.add_argument("--max_iterations", type=int, default=1500, help="Liczba iteracji uczenia")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# 2. Importy właściwe
import torch
from isaaclab.envs import ManagerBasedRLEnv
from walker_env_cfg import WalkerEnvCfg

from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlPpoActorCriticCfg
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
from isaaclab.utils import configclass

# 3. Konfiguracja hiperparametrów "Mózgu"
@configclass
class WalkerPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 15000  # Zmieniono z 1500 na 15 000 (ok. 6-12 godzin treningu)
    save_interval = 200     # Zapisuje model co 200 iteracji (oszczędność dysku)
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
        # Lekko zmniejszamy learning rate na długi dystans, żeby model precyzyjniej się uczył w późnych fazach
        learning_rate=5e-4, 
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

def main():
    env_cfg = WalkerEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    
    env = ManagerBasedRLEnv(cfg=env_cfg)
    env_wrapper = RslRlVecEnvWrapper(env)
    
    runner_cfg = WalkerPPORunnerCfg()
    
    # Bezpieczne tłumaczenie starszych klas konfiguracyjnych na nową formę wymaganą przez najnowsze rsl-rl
    installed_version = importlib.metadata.version("rsl-rl-lib")
    runner_cfg = handle_deprecated_rsl_rl_cfg(runner_cfg, installed_version)
    
    runner = OnPolicyRunner(env_wrapper, runner_cfg.to_dict(), log_dir="logs/rsl_rl/walker")
    
    print("[INFO] Rozpoczynam trening mózgu Walkera S2...")
    runner.learn(num_learning_iterations=runner_cfg.max_iterations, init_at_random_ep_len=True)
    
    env_wrapper.close()

if __name__ == "__main__":
    main()
    simulation_app.close()
