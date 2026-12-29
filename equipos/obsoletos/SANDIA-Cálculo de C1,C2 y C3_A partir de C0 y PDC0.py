import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import pvlib

# =========================================================
# DICCIONARIO
import os

# Obtiene el directorio actual y sube un nivel (la carpeta raíz 'NIMBUS')

# Ahora sí, importa tu módulo
import config as config

# =========================================================

# =========================================================
# 1. CARGA DE DATOS (TODOS LOS VOLTAJES)
# =========================================================
df = pd.read_csv(rutas.DATOS_INVERSOR / "obsoletos" / "curvasdeeficiencia.csv")

df = df.dropna()
df = df[df["Pdc"] > 0]

print(f"Puntos cargados: {len(df)}")

# =========================================================
# 2. PARÁMETROS FIJOS
# =========================================================
Pdco = 239905.12  # <-- valor calculado


C0 = 0.0  # <-- tu resultado


# =========================================================
# 3. MODELO (ajustando C1, C2, C3)
# =========================================================
def modelo_c123(X, c1, c2, c3):
    pdc, vdc = X

    inverter_params = {
        "Paco": config.P_ac_nominal_inv,
        "Pdco": Pdco,
        "Vdco": config.V_dco_inv,
        "Pso": config.P_so_inv,
        "Pnt": config.P_nt_inv,
        "C0": C0,
        "C1": c1,
        "C2": c2,
        "C3": c3,
    }

    pac = pvlib.inverter.sandia(vdc, pdc, inverter_params)
    return pac


# =========================================================
# 4. DATOS
# =========================================================
xdata = (df["Pdc"].values, df["Vdc"].values)
ydata = df["Pac"].values

# =========================================================
# 5. PESOS (MUY IMPORTANTE)
# =========================================================
weights = df["Pdc"].values / df["Pdc"].max()
sigma = 1 / weights

# =========================================================
# 6. AJUSTE
# =========================================================
popt, _ = curve_fit(
    modelo_c123,
    xdata,
    ydata,
    p0=[0.0, 0.0, -0.001],  # c3 inicial negativo ayuda mucho
    bounds=([-0.01, -1e-4, -0.01], [0.01, 1e-4, 0.01]),  # lower  # upper
    sigma=sigma,
    maxfev=40000,
)

c1_opt, c2_opt, c3_opt = popt

print("\n--- RESULTADOS ---")
print(f"C1: {c1_opt:.6e}")
print(f"C2: {c2_opt:.6e}")
print(f"C3: {c3_opt:.6e}")


# =========================================================
# 7. VALIDACIÓN
# =========================================================
def modelo_full(X):
    pdc, vdc = X

    inverter_params = {
        "Paco": config.P_ac_nominal_inv,
        "Pdco": Pdco,
        "Vdco": config.V_dco_inv,
        "Pso": config.P_so_inv,
        "Pnt": config.P_nt_inv,
        "C0": C0,
        "C1": c1_opt,
        "C2": c2_opt,
        "C3": c3_opt,
    }

    return pvlib.inverter.sandia(vdc, pdc, inverter_params)


# =========================================================
# 8. MÉTRICAS
# =========================================================
pac_pred = modelo_full(xdata)

residuos = ydata - pac_pred
rmse = np.sqrt(np.mean(residuos**2))
error_rel = np.mean(np.abs(residuos / ydata)) * 100

print("\n--- MÉTRICAS ---")
print(f"RMSE: {rmse:.2f} W")
print(f"Error relativo medio: {error_rel:.2f} %")

# =========================================================
# 9. GRÁFICO
# =========================================================

plt.figure(figsize=(10, 6))

for v in sorted(df["Vdc"].unique()):
    subset = df[df["Vdc"] == v]

    plt.scatter(subset["Pdc"], subset["Pac"], label=f"Datos {v} V")

    p_range = np.linspace(subset["Pdc"].min(), subset["Pdc"].max(), 100)
    pac_fit = modelo_full((p_range, np.full_like(p_range, v)))

    plt.plot(p_range, pac_fit, "--", label=f"Modelo {v} V")

plt.xlabel("Potencia DC [W]")
plt.ylabel("Potencia AC [W]")
plt.title("Ajuste C1, C2, C3 (modelo Sandia)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
