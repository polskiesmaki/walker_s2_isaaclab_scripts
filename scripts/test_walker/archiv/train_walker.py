import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=512)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# ──────────────────────────────────────────────
from walker_s2_env import WalkerS2Env, WalkerS2EnvCfg
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg # rsl_rl ist in Isaac Lab dabei
from rsl_rl.runners import OnPolicyRunner
import os

# Config
env_cfg = WalkerS2EnvCfg()
env_cfg.scene.num_envs = args.num_envs

# Environment erstellen
env = WalkerS2Env(cfg=env_cfg)

# PPO Config
runner_cfg = RslRlOnPolicyRunnerCfg(
    experiment_name="walker_s2_locomotion",
    run_name="first_run",
    max_iterations=3000,
    save_interval=100,
    log_interval=10,
)

# Training starten
runner = OnPolicyRunner(env, runner_cfg, log_dir="./logs", device="cuda")
runner.learn(num_learning_iterations=3000, init_at_random_ep_len=True)

env.close()
simulation_app.close()
