import argparse
import sys

from isaaclab.app import AppLauncher

# 1. Inicjalizacja aplikacji Isaac Sim przez launcher Isaac Lab
parser = argparse.ArgumentParser(description="Podgląd modelu Walker S2 - Isaac Lab API")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# --- IMPORTY (Dopiero po zainicjalizowaniu simulation_app) ---
import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg, InteractiveScene
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass

# 2. Konfiguracja Sceny Interaktywnej z naniesionymi poprawkami
@configclass
class WalkerS2SceneCfg(InteractiveSceneCfg):
    num_envs: int = 1
    env_spacing: float = 2.0
    
    # KRYTYCZNA ZMIANA NR 1: Wyłączenie replikacji fizyki
    # Replikator Isaac Lab aktywnie odcina (prunes) nietypowe siatki (np. head_pitch_01) 
    # znajdujące się poza folderem visuals/ lub posiadające błędy w primvars. 
    # Wyłączenie tej flagi zmusza środowisko do traktowania obiektu jako pojedynczego, 
    # nienaruszalnego bytu USD (dokładnie tak jak w natywnym API).
    replicate_physics = False
    
    # KRYTYCZNA ZMIANA NR 2: Wyłączenie Fabric w klonowaniu sceny
    clone_in_fabric = False  
    
    # Spawnujemy podłoże
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg()
    )
    
    # Spawnujemy słońce
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(1.0, 1.0, 1.0))
    )
    
    # Konfiguracja humanoida
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path="/home/rossmannwalker/walker_test/USD/export_usd/WalkerS2-Model-master/Collected_WalkerS2/test_head.usd",
            
            # KRYTYCZNA ZMIANA NR 3: Przywrócenie głębokiego kopiowania (True).
            # Likwiduje to logi o błędach "non-existent path" z cache'u w konsoli.
            copy_from_source = True, 
            
            # Ochrona relacji GeomSubset (np. materiały dla oczu robota)
            visual_material = None,
            
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=10.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=1,
                fix_root_link=False,
            )
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.91),
        ),
        
        # Ochrona przed błędem indeksowania PhysX (Isaac Sim 5.1.0)
        actuators={
            "all_actuated_and_fixed_joints": ImplicitActuatorCfg(
                joint_names_expr=[".*"], 
                stiffness=1000.0, 
                damping=100.0
            )
        }
    )

def main():
    # 3. Konfiguracja i inicjalizacja kontekstu symulacji (fizyka)
    # KRYTYCZNA ZMIANA NR 4: use_fabric=False całkowicie odcina fizykę od wymogów wektorowych, 
    # zapobiegając odrzucaniu uszkodzonych siatek przez potok Fabric.
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, use_fabric=False)
    sim = SimulationContext(sim_cfg)
    
    # Ustawienie widoku kamery na start
    sim.set_camera_view(eye=[2.5, 2.5, 1.5], target=[0.0, 0.0, 0.5])

    print("[INFO] Tworzenie środowiska i ładowanie konfigu...")
    scene_cfg = WalkerS2SceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    
    # Wymuszamy aktualizację wektorów i resetujemy symulację
    sim.reset()
    print("\n[INFO] Model Walker S2 załadowany do środowiska Isaac Lab! Kliknij PLAY w GUI.\n")

    # 4. Pętla podtrzymująca okno renderowania i krok symulacji
    while simulation_app.is_running():
        sim.step()

if __name__ == "__main__":
    main()
    simulation_app.close()
