@configclass
class WalkerS2FlatEnvCfg(WalkerS2BaseEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        
        # Wymuszenie idealnie płaskiego terenu
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        
        # Wyłączenie curriculum terenowego - robot ma się skupić na prędkości i stylu
        self.curriculum.terrain_levels = None
        
        # Tuning nagród specyficzny dla szybkiego poruszania się po płaskiej powierzchni
        self.rewards.track_lin_vel_xy_exp.weight = 1.5
        self.rewards.track_ang_vel_z_exp.weight = 1.0
        
        # Surowe kary za nieprawidłową postawę, zachęcające do pionowej sylwetki
        self.rewards.orientation.weight = -2.0
        self.rewards.base_height.weight = -10.0
