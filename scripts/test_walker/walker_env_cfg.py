import math
from dataclasses import MISSING
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.sensors import ImuCfg

import isaaclab.envs.mdp as mdp
from isaaclab.envs.mdp.commands import UniformVelocityCommandCfg

@configclass
class WalkerSceneCfg(InteractiveSceneCfg):
    num_envs = 4096 # Do treningu RL używamy tysięcy środowisk na GPU
    env_spacing = 4.0
    
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg()
    )
    
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(1.0, 1.0, 1.0))
    )

    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        # Zakładam, że przekonwertowałeś URDF do USD. Jeśli ładujesz URDF bezpośrednio, 
        # użyj sim_utils.UrdfFileCfg(urdf_path="sciezka/do/walker_s2.urdf",...)
        spawn=sim_utils.UsdFileCfg(
            usd_path="/home/rossmannwalker/walker_test/USD/export_usd/WalkerS2-Model-master/Collected_WalkerS2/test_head.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=10.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=12,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.91),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={".*": 0.0}, # Wszystkie stawy na 0
        ),
        # Podział aktuatorów Sim-to-Real na podstawie Twojego URDF
        actuators={
            "legs": ImplicitActuatorCfg(
                joint_names_expr=[".*hip.*", ".*knee.*", ".*ankle.*"], 
                stiffness=300.0, # Nogi muszą być bardzo sztywne
                damping=30.0,
                effort_limit_sim=225.0, # Zgodne z URDF
            ),
            "arms_and_torso": ImplicitActuatorCfg(
                joint_names_expr=[".*shoulder.*", ".*elbow.*", ".*wrist.*", ".*waist.*", ".*head.*"], 
                stiffness=100.0, # Ręce i tułów bardziej podatne
                damping=10.0,
                effort_limit_sim=80.0,
            )
        }
    )

    imu_sensor = ImuCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link", # Dopasowane do nazwy z URDF
        update_period=0.02, 
        gravity_bias=(0.0, 0.0, 9.81)
    )

@configclass
class WalkerRewardsCfg:
    # --- 1. GŁÓWNE ZADANIA (Przetrwanie i podążanie za celem) ---
    alive = RewTerm(func=mdp.is_alive, weight=0.5)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-100.0)
    
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=3.5,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )

    # --- 2. ESTETYKA CHODU (Wymuszanie "ludzkiej" sylwetki) ---
    # Karze za pochylanie tułowia (wymusza wyprostowaną postawę)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.5)
    
    # Karze za podskakiwanie (wymusza płynne kroczenie do przodu bez falowania góra-dół)
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)

    # --- 3. PŁYNNOŚĆ I OCHRONA SILNIKÓW (Transfer Sim-to-Real) ---
    # Podwojona kara za drgania (zapobiega wibrowaniu stawów)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.1)
    
    # Karze za zbyt szybkie/agresywne wymachiwanie nogami
    joint_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)
    
    # Większa kara za nadużywanie momentu obrotowego (wymusza luźniejszy chód)
    joint_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-0.05)

    # Utrzymuje ręce w bezruchu (izoluje problem chodzenia na nogach)
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*shoulder.*", ".*elbow.*", ".*wrist.*"])}
    )
        

@configclass
class WalkerTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    root_height_below_minimum = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": 0.65} # Miednica (base_link) poniżej 65 cm to upadek
    )

@configclass
class WalkerObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True # Szum dla lepszego transferu na robota
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

@configclass
class WalkerActionsCfg:
    joint_position = mdp.JointPositionActionCfg(
        asset_name="robot", 
        joint_names=[".*"], 
        scale=0.5 # Skaluje wyjście z sieci neuronowej (np. max +-0.5 radiana na krok)
    )

@configclass
class WalkerCommandsCfg:
    base_velocity = UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(4.0, 8.0), 
        rel_standing_envs=0.1,
        rel_heading_envs=1.0,
        heading_command=False, 
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 1.0),   
            lin_vel_y=(-0.3, 0.3),   
            ang_vel_z=(-1.0, 1.0),   
        ),
    )

@configclass
class WalkerEnvCfg(ManagerBasedRLEnvCfg):
    scene = WalkerSceneCfg(num_envs=4096, env_spacing=4.0)
    observations = WalkerObservationsCfg()
    actions = WalkerActionsCfg()
    rewards = WalkerRewardsCfg()
    terminations = WalkerTerminationsCfg()
    commands = WalkerCommandsCfg()
    
    def __post_init__(self):
        self.sim.dt = 0.005 # 200 Hz fizyka (wymagane dla stabilności ciężkich humanoidów)
        self.decimation = 4  # Sieć działa przy 50 Hz (200 / 4)
        self.episode_length_s = 20.0
