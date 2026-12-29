import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import pvlib
import os

# =========================================================
# DICCIONARIO Y RUTAS
# =========================================================

import config as config

# IMPORTAMOS LA FUNCIÓN DE TUS UTILS
from recurso_solar.utils.utils_general import calcular_metricas

# =========================================================
# 1. CARGA DE DATOS
# =========================================================
df = pd.read_csv(rutas.DATOS_INVERSOR / "obsoletos" / "datos_inversor_huawei_sin1300V.csv")
df = df.dropna()
df = df[df["Pdc"] > 0]
# Excluimos 1080V como habías pedido antes para mejorar el ajuste
df = df[df["Vdc"] != 1080]

print(f"Puntos cargados para el ajuste: {len(df)}")

# =========================================================
# 2. PARÁMETROS FIJOS
# =========================================================
Pdco = 239209.77
C0 = 0.0


# =========================================================
# 3. MODELO PARA AJUSTE (C1, C2, C3)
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
    return pvlib.inverter.sandia(vdc, pdc, inverter_params)


# =========================================================
# 4. DATOS Y PESOS
# =========================================================
xdata = (df["Pdc"].values, df["Vdc"].values)
ydata = df["Pac"].values  # Esta es nuestra "medida" real

weights = df["Pdc"].values / df["Pdc"].max()
sigma = 1 / weights

# =========================================================
# 5. AJUSTE
# =========================================================
popt, _ = curve_fit(
    modelo_c123,
    xdata,
    ydata,
    p0=[0.0, 0.0, -0.001],
    bounds=([-0.01, -1e-4, -0.01], [0.01, 1e-4, 0.01]),
    sigma=sigma,
    maxfev=40000,
)

c1_opt, c2_opt, c3_opt = popt


# =========================================================
# 6. VALIDACIÓN USANDO LA FUNCIÓN DE UTILS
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


# Generamos la predicción con los parámetros óptimos
pac_predicha = modelo_full(xdata)

# LLAMADA A LA FUNCIÓN EXTERNA
# medida = ydata (Pac real), estimativo = pac_predicha (Pac del modelo)
metricas_ajuste = calcular_metricas(ydata, pac_predicha)

print("\n--- RESULTADOS DEL AJUSTE ---")
print(f"C1: {c1_opt:.6e}")
print(f"C2: {c2_opt:.6e}")
print(f"C3: {c3_opt:.6e}")

print("\n--- MÉTRICAS DE VALIDACIÓN (Sandia vs Real) ---")
print(metricas_ajuste)

# =========================================================
# 7. GRÁFICO
# =========================================================
plt.figure(figsize=(10, 6))
for v in sorted(df["Vdc"].unique()):
    subset = df[df["Vdc"] == v]
    plt.scatter(subset["Pdc"], subset["Pac"], label=f"Real {v} V", alpha=0.5)

    p_range = np.linspace(subset["Pdc"].min(), subset["Pdc"].max(), 100)
    pac_fit = modelo_full((p_range, np.full_like(p_range, v)))
    plt.plot(p_range, pac_fit, "--", label=f"Ajuste {v} V")

plt.xlabel("Potencia DC [W]")
plt.ylabel("Potencia AC [W]")
plt.title("Validación de Ajuste de Parámetros Sandia - NIMBUS")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
