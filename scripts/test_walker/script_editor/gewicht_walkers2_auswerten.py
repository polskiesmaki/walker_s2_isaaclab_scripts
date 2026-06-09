import omni.usd
from pxr import UsdPhysics, Usd

stage = omni.usd.get_context().get_stage()
root_path = "/s2_v1" # Ścieżka do Twojego robota
total_mass = 0.0
count = 0

# Przeszukujemy całe drzewo robota
for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
    if prim.HasAPI(UsdPhysics.MassAPI):
        mass_api = UsdPhysics.MassAPI(prim)
        m = mass_api.GetMassAttr().Get()
        if m:
            total_mass += m
            count += 1

print(f"--- ANALIZA MASY CAŁKOWITEJ ---")
print(f"Liczba elementów z masą: {count}")
print(f"Całkowita masa modelu: {total_mass:.2f} kg")

if total_mass < 50:
    print("ALERT: Robot wydaje się za lekki! Sprawdź, czy wszystkie linki mają MassAPI.")
