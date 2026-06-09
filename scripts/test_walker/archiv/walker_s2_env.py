import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
import math

# ── Robot Config (Werte aus deinem URDF) ──────────────────────────
WALKER_S2_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path="/home/rossmannwalker/walker_test/USD/export_usd/WalkerS2-Model-master/Collected_WalkerS2/test_head.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=10.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=2,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.05),
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={
            "L_hip_pitch_joint":  0.3,
            "R_hip_pitch_joint":  0.3,
            "L_knee_pitch_joint": -0.6,
            "R_knee_pitch_joint": -0.6,
            "L_ankle_pitch_joint": 0.3,
            "R_ankle_pitch_joint": 0.3,
            ".*": 0.0,
        },
    ),
    actuators={
        "legs_strong": ImplicitActuatorCfg(
            joint_names_expr=[
                "L_hip_roll_joint", "L_hip_pitch_joint", "L_knee_pitch_joint",
                "R_hip_roll_joint", "R_hip_pitch_joint", "R_knee_pitch_joint",
            ],
            effort_limit=225.0,
            velocity_limit=9.5993,
            stiffness=150.0,
            damping=8.0,
        ),
        "legs_weak": ImplicitActuatorCfg(
            joint_names_expr=[
                "L_hip_yaw_joint", "L_ankle_pitch_joint", "L_ankle_roll_joint",
                "R_hip_yaw_joint", "R_ankle_pitch_joint", "R_ankle_roll_joint",
            ],
            effort_limit=65.0,
            velocity_limit=8.7266,
            stiffness=40.0,
            damping=3.0,
        ),
        # Arme/Kopf/Taille: steif halten, nicht trainieren
        "upper_body": ImplicitActuatorCfg(
            joint_names_expr=[".*shoulder.*", ".*elbow.*", ".*wrist.*",
                               "waist.*", "head.*"],
            effort_limit=80.0,
            velocity_limit=3.1416,
            stiffness=300.0,
            damping=20.0,
        ),
    },
)

# ── Environment Config ─────────────────────────────────────────────
@configclass
class WalkerS2EnvCfg(DirectRLEnvCfg):
    decimation: int = 4
    episode_length_s: float = 20.0
    action_space: int = 12
    observation_space: int = 45
    state_space: int = 0
    # Simulation
    sim: SimulationCfg = SimulationCfg(dt=0.005, render_interval=4)
    
    # Szene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=512,          # Anzahl paralleler Roboter
        env_spacing=2.5,
        replicate_physics=True,
    )
    
    
    action_scale = 0.5         # Skalierung der Policy-Ausgaben


# ── Environment Klasse ─────────────────────────────────────────────
class WalkerS2Env(DirectRLEnv):
    cfg: WalkerS2EnvCfg

    def __init__(self, cfg: WalkerS2EnvCfg, **kwargs):
        super().__init__(cfg, **kwargs)
        
        # Beingelenk-Indices finden
        self._leg_joint_ids, _ = self.robot.find_joints([
            "L_hip_roll_joint", "L_hip_yaw_joint", "L_hip_pitch_joint",
            "L_knee_pitch_joint", "L_ankle_pitch_joint", "L_ankle_roll_joint",
            "R_hip_roll_joint", "R_hip_yaw_joint", "R_hip_pitch_joint",
            "R_knee_pitch_joint", "R_ankle_pitch_joint", "R_ankle_roll_joint",
        ])
        
        self._previous_actions = torch.zeros(
        self.num_envs, self.cfg.action_space, device=self.device
        )
        
    def _setup_scene(self):
        """Szene aufbauen"""
        self.robot = Articulation(WALKER_S2_CFG)
        
        # Boden
        cfg_ground = sim_utils.GroundPlaneCfg()
        cfg_ground.func("/World/Ground", cfg_ground)
        
        # Licht
        cfg_light = sim_utils.DomeLightCfg(intensity=2000.0)
        cfg_light.func("/World/Light", cfg_light)
        
        self.scene.articulations["robot"] = self.robot

    def _pre_physics_step(self, actions: torch.Tensor):
        """Actions von Policy → Gelenkbefehle"""
        self._previous_actions = actions.clone()
        
        # Policy gibt Werte ~[-1, 1] → skalieren
        scaled = actions * self.cfg.action_scale
        
        # Auf Default-Position addieren (Policy lernt Abweichungen)
        targets = (
            self.robot.data.default_joint_pos[:, self._leg_joint_ids] + scaled
        )
        self.robot.set_joint_position_target(targets, joint_ids=self._leg_joint_ids)

    def _apply_action(self):
        self.robot.write_data_to_sim()

    def _get_observations(self) -> dict:
        """
        Observation (45 Werte):
          3  – Basisgeschwindigkeit linear
          3  – Basisgeschwindigkeit angular  
          3  – Projected Gravity (Neigung)
          12 – Gelenkpositionen (Beine)
          12 – Gelenkgeschwindigkeiten (Beine)
          12 – Previous Actions
        """
        base_lin_vel  = self.robot.data.root_lin_vel_b          # (N, 3)
        base_ang_vel  = self.robot.data.root_ang_vel_b          # (N, 3)
        proj_gravity  = self.robot.data.projected_gravity_b     # (N, 3)
        joint_pos     = self.robot.data.joint_pos[:, self._leg_joint_ids]  # (N, 12)
        joint_vel     = self.robot.data.joint_vel[:, self._leg_joint_ids]  # (N, 12)
        
        obs = torch.cat([
            base_lin_vel,
            base_ang_vel,
            proj_gravity,
            joint_pos,
            joint_vel,
            self._previous_actions,
        ], dim=-1)
        
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        """
        Reward Design:
          + Vorwärts laufen
          + Aufrecht bleiben
          - Energie verbrauchen
          - Fallen
        """
        # Vorwärtsgeschwindigkeit (x-Achse im Base-Frame)
        forward_vel = self.robot.data.root_lin_vel_b[:, 0]
        forward_reward = torch.clip(forward_vel, 0.0, 1.5)  # max 1.5 m/s belohnen
        
        # Aufrecht: gravity projection z sollte ~-1 sein (Körper gerade)
        upright = -self.robot.data.projected_gravity_b[:, 2]  # -1 = perfekt
        
        # Energiestrafe: |Drehmoment| * |Geschwindigkeit|
        joint_vel = self.robot.data.joint_vel[:, self._leg_joint_ids]
        joint_effort = self.robot.data.applied_torque[:, self._leg_joint_ids]
        energy_penalty = torch.sum(torch.abs(joint_effort * joint_vel), dim=-1)
        
        # Action-Glattheit (verhindert zitternde Bewegungen)
        action_rate = torch.sum(
            torch.square(self._previous_actions), dim=-1
        )
        
        # Höhe: Roboter soll ~1.0m hoch bleiben
        height = self.robot.data.root_pos_w[:, 2]
        height_reward = torch.clip(height - 0.5, 0.0, 0.6)  # unter 0.5m = 0
        
        reward = (
            2.0 * forward_reward
            + 1.0 * upright
            + 0.5 * height_reward
            - 0.001 * energy_penalty
            - 0.01  * action_rate
        )
        
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Wann ist eine Episode zu Ende?"""
        # Gefallen: Körper unter 0.5m
        height = self.robot.data.root_pos_w[:, 2]
        fallen = height < 0.5
        
        # Zu stark geneigt
        proj_grav_z = self.robot.data.projected_gravity_b[:, 2]
        tipped = proj_grav_z > -0.5  # z < -0.5 = zu schief
        
        terminated = fallen | tipped
        
        # Timeout (Episode zu lang)
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        
        return terminated, time_out

    def _reset_idx(self, env_ids: torch.Tensor):
        """Roboter zurücksetzen"""
        super()._reset_idx(env_ids)
        self._previous_actions[env_ids] = 0.0
        
        # Leichte zufällige Startposition (Domain Randomization Basis)
        noise = torch.randn(len(env_ids), device=self.device) * 0.05
        self.robot.data.joint_pos[env_ids, :] = (
            self.robot.data.default_joint_pos[env_ids, :] 
            + noise.unsqueeze(-1)
        )
