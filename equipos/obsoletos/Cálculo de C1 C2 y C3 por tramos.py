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

# 1. CONFIGURACIÓN Y CARGA DE DATOS

# =========================================================

df = pd.read_csv(
    rutas.DATOS_INVERSOR / "obsoletos" / "curvas_930_1080_1200.csv", sep=";", decimal=","
).dropna()

df = df[df["Pdc"] > 0]


C0 = 0.0

p_max = df["Pdc"].max()


# DIVISIÓN EN 4 TRAMOS (Cuartiles)

limites = [
    0,
    p_max * 0.5,
    p_max * 0.74,
    p_max * 1,
    p_max,
]  # Los dos primeros tramos funcionan bien - ver lo demas

etiquetas = [
    "Tramo 1 (0-25%)",
    "Tramo 2 (25-50%)",
    "Tramo 3 (50-75%)",
    "Tramo 4 (75-100%)",
]


def modelo_sandia_fit(X, c1, c2, c3, pdco_fit):
    """

    Modelo de Sandia con Pdco liberado como parámetro de ajuste.

    """

    pdc, vdc = X

    params = {
        "Paco": 200000,
        "Pdco": pdco_fit,  # Variable de ajuste
        "Vdco": 1080,
        "Pso": 100,
        "Pnt": 1,
        "C0": C0,
        "C1": c1,
        "C2": c2,
        "C3": c3,
    }

    return pvlib.inverter.sandia(vdc, pdc, params)


# =========================================================

# 2. OPTIMIZACIÓN INDEPENDIENTE POR TRAMOS (Pdco LIBRE)

# =========================================================

sets_parametros = {}


print("\n" + "=" * 60)

print("REPORTE DE AJUSTE PIECEWISE: C1, C2, C3 Y Pdco LIBERADOS")

print("=" * 60)


for i in range(4):

    mask = (df["Pdc"] > limites[i]) & (df["Pdc"] <= limites[i + 1])

    df_tramo = df[mask]

    if not df_tramo.empty:

        xdata = (df_tramo["Pdc"].values, df_tramo["Vdc"].values)

        ydata = df_tramo["Pac"].values

        sigma = 1 / (df_tramo["Pdc"].values / p_max)

        # p0 y bounds incluyen ahora el cuarto parámetro (Pdco)

        # Orden: [c1, c2, c3, pdco]

        p0_local = [0.0, 0.0, -0.001, 240000]

        lower_b = [-0.01, -1e-4, -0.01, 180000]

        upper_b = [0.01, 1e-4, 0.01, 260000]

        popt, _ = curve_fit(
            modelo_sandia_fit,
            xdata,
            ydata,
            p0=p0_local,
            bounds=(lower_b, upper_b),
            sigma=sigma,
            maxfev=20000,
        )

        sets_parametros[etiquetas[i]] = popt

        pred = modelo_sandia_fit(xdata, *popt)

        rmse = np.sqrt(np.mean((ydata - pred) ** 2))

        print(f"\n> {etiquetas[i].upper()}")

        print(f"  Rango: {limites[i]:.0f} a {limites[i+1]:.0f} W")

        print(f"  C1: {popt[0]:.4e} | C2: {popt[1]:.4e} | C3: {popt[2]:.4e}")

        print(f"  Pdco Ajustado: {popt[3]:.2f} W | RMSE: {rmse:.2f} W")


# =========================================================

# 3. FUNCIÓN PREDICTORA Y GRÁFICA

# =========================================================


def predict_piecewise(pdc_val, vdc_val):

    if pdc_val <= limites[1]:

        popt = sets_parametros[etiquetas[0]]

    elif pdc_val <= limites[2]:

        popt = sets_parametros[etiquetas[1]]

    elif pdc_val <= limites[3]:

        popt = sets_parametros[etiquetas[2]]

    else:

        popt = sets_parametros[etiquetas[3]]

    return modelo_sandia_fit((pdc_val, vdc_val), *popt)


v_predict_piecewise = np.vectorize(predict_piecewise)


plt.figure(figsize=(12, 8))

colores = {930: "tab:blue", 1080: "tab:orange", 1200: "tab:green"}


for v in sorted(df["Vdc"].unique()):

    subset = df[df["Vdc"] == v]

    color = colores.get(v, "black")

    plt.scatter(
        subset["Pdc"], subset["Pac"], label=f"Datos {v}V", color=color, alpha=0.3, s=30
    )

    p_range = np.linspace(subset["Pdc"].min(), subset["Pdc"].max(), 500)

    pac_fit = v_predict_piecewise(p_range, v)

    plt.plot(
        p_range, pac_fit, "--", color=color, linewidth=2, label=f"Modelo Piecewise {v}V"
    )


for l in limites[1:-1]:

    plt.axvline(l, color="gray", linestyle=":", alpha=0.5)


plt.xlabel("Potencia DC ($P_{dc}$) [W]")

plt.ylabel("Potencia AC ($P_{ac}$) [W]")

plt.title("Ajuste de Parámetros Sandia (Piecewise) con $P_{dc0}$ Flexible")

plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

plt.grid(True, linestyle=":", alpha=0.4)

plt.tight_layout()

plt.show()
