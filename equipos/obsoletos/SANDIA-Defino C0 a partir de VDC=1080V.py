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
# CONFIGURACIÓN DE RUTAS
# =========================================================

import config as config

# =========================================================
# CARGA Y FILTRADO DE DATOS (VDC = 1080V)
# =========================================================
# El archivo usa ';' como separador y ',' para decimales
df = pd.read_csv(
    rutas.DATOS_INVERSOR / "obsoletos" / "curvas_930_1080_1200.csv", sep=";", decimal=","
)

# Filtrado por tensión nominal de operación (1080V)
df_1080 = df[df["Vdc"] == 1080].dropna()
df_1080 = df_1080[df_1080["Pdc"] > 0]

pdc = df_1080["Pdc"].values
pac = df_1080["Pac"].values


# =========================================================
# MODELO MATEMÁTICO (SANDIA)
# =========================================================
def modelo(pdc_input, c0, pdco):
    inverter_params = {
        "Paco": config.P_ac_nominal_inv,
        "Pdco": pdco,
        "Vdco": 1080,  # Tensión de referencia para este ajuste
        "Pso": config.P_so_inv,
        "Pnt": config.P_nt_inv,
        "C0": c0,
        "C1": 0,
        "C2": 0,
        "C3": 0,
    }
    # Se utiliza 1080 como valor de tensión de entrada DC
    return pvlib.inverter.sandia(1080, pdc_input, inverter_params)


# =========================================================
# AJUSTE DE PARÁMETROS MEDIANTE MÍNIMOS CUADRADOS
# =========================================================
weights = pdc / pdc.max()
sigma_vec = 1 / weights

popt, _ = curve_fit(
    modelo,
    pdc,
    pac,
    p0=[0.01, 220000],
    bounds=([0, 180000], [0.05, 260000]),
    sigma=sigma_vec,
    maxfev=30000,
)

c0_opt, pdco_opt = popt

# =========================================================
# RESULTADOS Y GRÁFICA DE VALIDACIÓN
# =========================================================
print(f"\n--- RESULTADOS PARA VDC = 1080V ---")
print(f"C0 optimizado: {c0_opt:.6f}")
print(f"Pdco ajustado: {pdco_opt:.2f} W")

pdc_range = np.linspace(pdc.min(), pdc.max(), 200)
pac_fit = modelo(pdc_range, *popt)

plt.figure(figsize=(9, 5))
plt.scatter(pdc, pac, alpha=0.6, label="Datos Curva 1080V")
plt.plot(pdc_range, pac_fit, "r--", label=f"Ajuste Sandia (C0={c0_opt:.4f})")

plt.xlabel("Potencia DC [W]")
plt.ylabel("Potencia AC [W]")
plt.title("Caracterización del Inversor Huawei (1080V)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
