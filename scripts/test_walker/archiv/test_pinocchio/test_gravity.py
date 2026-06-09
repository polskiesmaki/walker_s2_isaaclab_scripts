import pinocchio as pin
import numpy as np

# 1. Pfad zu deiner URDF-Datei (BITTE ANPASSEN)
urdf_pfad = "/home/rossmannwalker/walker_test/URDF/s2.urdf" 

print(f"Lade Modell von: {urdf_pfad}")

try:
    # 2. Modell aus der URDF bauen
    model = pin.buildModelFromUrdf(urdf_pfad)
    data = model.createData()
    print(f"Erfolg! Der Roboter hat {model.nv} Freiheitsgrade (motorgesteuerte Gelenke).")
    
    # 3. Wir setzen den Roboter in eine "Null-Position" (alle Gelenkwinkel auf 0)
    # pin.neutral(model) gibt uns ein Array mit Nullen in der richtigen Größe
    q_aktuell = pin.neutral(model) 
    
    # 4. DIE MAGIE: Pinocchio berechnet den Gravitationsvektor G(q)
    # Das ist die Kraft, die die Erde auf jedes Gelenk ausübt.
    tau_gravity = pin.computeGeneralizedGravity(model, data, q_aktuell)
    
    # 5. Ergebnisse anzeigen
    print("\n--- GEWICHTSKOMPENSATION (Drehmomente in Nm) ---")
    
    # Wir iterieren durch alle Gelenke und zeigen den benötigten Gegenstrom an
    for i, name in enumerate(model.names[1:]): # Index 0 ist das Universum/Basis
        drehmoment = tau_gravity[i]
        # Wir filtern winzige Werte (nahe null) heraus, der Übersichtlichkeit halber
        if abs(drehmoment) > 0.01:
            print(f"Gelenk '{name}': {drehmoment:.3f} Nm")
            
except Exception as e:
    print(f"Fehler beim Laden der URDF: {e}")
