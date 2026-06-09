import pinocchio as pin
import numpy as np
import math
import time

urdf_pfad = "/home/rossmannwalker/walker_test/URDF/s2.urdf"
model = pin.buildModelFromUrdf(urdf_pfad)
data = model.createData()

# Finde den Index für die rechte Schulter (Roll-Gelenk)
gelenk_name = 'R_shoulder_roll_joint'
gelenk_id = model.getJointId(gelenk_name)

# Das ist die "Adresse" dieses Motors in den Daten-Arrays von Pinocchio
q_index = model.joints[gelenk_id].idx_q
v_index = model.joints[gelenk_id].idx_v

print(f"\n--- DYNAMISCHER TEST FÜR: {gelenk_name} ---")
print("Wir simulieren, dass der Arm langsam von der T-Pose (0°) nach unten sinkt (90°).")
print("-" * 60)

# Schleife von 0 Grad bis 90 Grad (in 10-Grad-Schritten)
for winkel_grad in range(0, 91, 10):
    # Pinocchio rechnet in Radiant (Bogenmaß), also müssen wir umrechnen
    winkel_rad = math.radians(winkel_grad)
    
    # 1. Wir starten mit der Basis-Pose
    q_aktuell = pin.neutral(model)
    
    # 2. Wir verändern NUR den Winkel der rechten Schulter
    q_aktuell[q_index] = winkel_rad
    
    # 3. Pinocchio berechnet die Schwerkraft für diese NEUE Haltung in Mikrosekunden
    tau_gravity = pin.computeGeneralizedGravity(model, data, q_aktuell)
    
    # 4. Wir lesen das exakte Drehmoment für unseren spezifischen Motor aus
    drehmoment = tau_gravity[v_index]
    
    print(f"Arm-Winkel: {winkel_grad:2d}°  ->  Motor muss {drehmoment:6.3f} Nm dagegenhalten")
    time.sleep(0.5) # Kurze Pause für einen schönen Matrix-Effekt im Terminal
