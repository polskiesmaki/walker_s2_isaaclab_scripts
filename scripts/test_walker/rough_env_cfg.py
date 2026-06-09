@configclass
class WalkerS2RoughEnvCfg(WalkerS2BaseEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        
        # Aktywacja generatorów nieregularnego terenu
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator.sub_terrains["random_rough"].noise_range = (0.01, 0.05)
        self.scene.terrain.terrain_generator.sub_terrains["random_rough"].noise_step = 0.01
        self.scene.terrain.terrain_generator.sub_terrains["boxes"].grid_height_range = (0.02, 0.08)
        
        # Włączenie uczenia programowego (Curriculum Learning)
        self.curriculum.terrain_levels = True 
        
        # Odkształcenie Losowe Domeny (Domain Randomization)
        # 1. Losowa modyfikacja masy całkowitej (imitacja zmian sprzętowych/baterii)
        self.events.add_base_mass.params["mass_distribution_params"] = (-5.0, 5.0)
        self.events.add_base_mass.params["asset_cfg"].body_names = "base"
        
        # 2. Rygorystyczne perturbacje zewnętrzne (pchnięcia) dla odporności kinodynamicznej
        self.events.base_external_force_torque.params["asset_cfg"].body_names = "base"
        self.events.base_external_force_torque.params["force_range"] = (-300.0, 300.0)
        
        # Zwiększona rola nagród za unikanie poślizgu w trudnym terenie
        self.rewards.feet_slip.weight = -0.25
        self.rewards.undesired_contacts.weight = -1.0 # Karzemy za potknięcia np. dotyk kolanem
