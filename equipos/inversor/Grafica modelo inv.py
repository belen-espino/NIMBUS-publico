import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import pandas as pd
import numpy as np
from scipy.optimize import curve_fit, minimize
import matplotlib.pyplot as plt
import pvlib

import os


# 3. IMPORTACIÓN DE TU FUNCIÓN EXTERNA (Ahora Python sí encuentra el paquete)
from recurso_solar.utils.utils_general import calcular_metricas
import config

# =========================================================
# 1. CARGA DE DATOS Y MODELO EXPLÍCITO
# =========================================================
df = pd.read_csv(
    rutas.DATOS_INVERSOR / "curvas_de_eficiencia_2.0.csv", sep=";", decimal=","
).dropna()

# Filtro estricto de eficiencia energética (Consistencia termodinámica)
df = df[(df["Pdc"] > 0) & (df["Pac"] > 0)]
df = df[df["Pac"] < df["Pdc"]]

p_min = df["Pdc"].min()
p_max = df["Pdc"].max()

# Parámetros fijos de catálogo/diseño del inversor
PACO = config.P_ac_nominal_inv
VDCO = config.V_dco_inv
PSO = config.P_so_inv


def modelo_sandia_explicito(X, c0, c1, c2, c3, pdco_fit):
    pdc, vdc = X
    delta_v = vdc - VDCO
    A = pdco_fit * (1.0 + c1 * delta_v)
    B = PSO * (1.0 + c2 * delta_v)
    C = c0 * (1.0 + c3 * delta_v)
    denominador = A - B
    denominador = np.where(denominador == 0, 1e-6, denominador)
    termino_lineal = (PACO / denominador) - (C * denominador)
    pac_calculada = termino_lineal * (pdc - B) + C * ((pdc - B) ** 2)
    return np.where(pdc < B, 0.0, pac_calculada)


def ajustar_tramo_local(df_sub):
    """
    Ejecuta la regresión por mínimos cuadrados en un subdominio específico.
    Devuelve los parámetros óptimos y la suma de residuos cuadrados (SSR).
    """
    if len(df_sub) < 15:  # Resguardo de seguridad estadística por tramo
        return None, np.inf
    xdata = (df_sub["Pdc"].values, df_sub["Vdc"].values)
    ydata = df_sub["Pac"].values
    try:
        p0_params = [1e-6, 0.0, 0.0, -0.001, 240000]
        bounds_inf = [-1e-3, -0.01, -5, -1, 150000]
        bounds_sup = [1e-3, 0.01, 1e-4, 1, 300000]
        popt, _ = curve_fit(
            modelo_sandia_explicito,
            xdata,
            ydata,
            p0=p0_params,
            bounds=(bounds_inf, bounds_sup),
            maxfev=20000,
        )
        pred = modelo_sandia_explicito(xdata, *popt)
        ssr = np.sum((ydata - pred) ** 2)
        return popt, ssr
    except:
        return None, np.inf


# =========================================================
# 2. FUNCIÓN DE COSTO PARA OPTIMIZACIÓN GLOBAL DEL RMSE
# =========================================================


def funcion_costo_global(fronteras_internas):
    """
    Calcula el RMSE global de la planta barriendo los 4 tramos definidos
    por el vector dinámico de fronteras_internas.
    """
    # Reconstrucción del vector completo de límites garantizando ordenamiento
    limites_completos = np.sort(np.concatenate(([p_min], fronteras_internas, [p_max])))
    # Penalización estricta si las fronteras se cruzan o violan la densidad (N >= 5)
    tensiones_requeridas = [930, 1080, 1200]
    ssr_total = 0
    for i in range(4):
        mask = (df["Pdc"] >= limites_completos[i]) & (
            df["Pdc"] <= limites_completos[i + 1]
        )
        df_sub = df[mask]
        # Validar restricción booleana de muestras por tensión
        for v in tensiones_requeridas:
            if len(df_sub[df_sub["Vdc"] == v]) < 5:
                return 1e12  # Retorna un costo masivo si viola la restricción física
        _, ssr_tramo = ajustar_tramo_local(df_sub)
        if ssr_tramo == np.inf:
            return 1e12
        ssr_total += ssr_tramo
    # Retorna el RMSE Global de la optimización
    return np.sqrt(ssr_total / len(df))


# =========================================================
# 3. EJECUCIÓN DE LA OPTIMIZACIÓN GLOBAL DESACOPLADA
# =========================================================
print("Iniciando lazo de optimización global para la selección de tramos...")

# Estimación inicial de las 3 fronteras internas (dividiendo el dominio en 4 tramos simétricos)
fronteras_iniciales = np.linspace(p_min, p_max, 5)[1:-1]

# Minimización de la superficie de error global mediante Nelder-Mead
resultado_global = minimize(
    funcion_costo_global,
    fronteras_iniciales,
    method="Nelder-Mead",
    options={"maxiter": 150, "xatol": 50, "fatol": 0.1},
)

# Consolidación de las fronteras óptimas encontradas
fronteras_optimas = np.sort(resultado_global.x)
limites = np.concatenate(([0], fronteras_optimas, [p_max]))


def set_plot_style(
    figsize=(10, 6), axis_labelsize=14, title_size=16, legend_size=12, grid=True
):

    plt.rc("figure", figsize=figsize)
    plt.rc("axes", labelsize=axis_labelsize, titlesize=title_size, grid=grid)
    plt.rc("legend", fontsize=legend_size)


# =========================================================
# 4. REPORTES Y VISUALIZACIÓN GRÁFICA CON PVLIB
# =========================================================
sets_parametros = {}
etiquetas = ["Tramo I", "Tramo II", "Tramo III", "Tramo IV"]
final_rmses = []

print("\n" + "=" * 80)
print("REPORTE DE AJUSTE CON MINIMIZACIÓN GLOBAL DEL RMSE")
print("=" * 80)

ssr_verificacion = 0
for i in range(4):
    mask = (df["Pdc"] >= limites[i]) & (df["Pdc"] <= limites[i + 1])
    popt, ssr_tramo = ajustar_tramo_local(df[mask])
    sets_parametros[etiquetas[i]] = popt
    rmse_local = np.sqrt(ssr_tramo / len(df[mask]))
    final_rmses.append(rmse_local)
    ssr_verificacion += ssr_tramo
    print(
        f"{etiquetas[i]}: [{limites[i]:.0f} - {limites[i+1]:.0f}] W | RMSE Local: {rmse_local:.2f} W"
    )
    print(f"          -> C0: {popt[0]:.4e} | C1: {popt[1]:.4e} | C2: {popt[2]:.4e}")
    print(f"          -> C3: {popt[3]:.4e} | Pdco: {popt[4]:.2f} W\n")
rmse_global_final = np.sqrt(ssr_verificacion / len(df))
print("-" * 80)
print(f"RMSE GLOBAL CONSOLIDADO DEL MODELADO: {rmse_global_final:.2f} W")
print("-" * 80)


def predict_piecewise_pvlib(pdc, vdc):
    for i in range(4):
        if pdc <= limites[i + 1]:
            popt = sets_parametros[etiquetas[i]]
            params = {
                "Paco": PACO,
                "Pdco": popt[4],
                "Vdco": VDCO,
                "Pso": PSO,
                "Pnt": 50,
                "C0": popt[0],
                "C1": popt[1],
                "C2": popt[2],
                "C3": popt[3],
            }
            return pvlib.inverter.sandia(vdc, pdc, params)
    popt_abs = sets_parametros[etiquetas[-1]]
    params_abs = {
        "Paco": PACO,
        "Pdco": popt_abs[4],
        "Vdco": VDCO,
        "Pso": PSO,
        "Pnt": 50,
        "C0": popt_abs[0],
        "C1": popt_abs[1],
        "C2": popt_abs[2],
        "C3": popt_abs[3],
    }
    return pvlib.inverter.sandia(vdc, pdc, params_abs)


v_predict_pvlib = np.vectorize(predict_piecewise_pvlib)

# ---------------------------------------------------------
# CONFIGURACIÓN ESTÉTICA Y RENDERIZADO
# ---------------------------------------------------------
# Tamaños por defecto de las figuras
plt.rcParams.update(
    {
        "font.size": 13,
        "axes.labelsize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 13,
    }
)

# Colores: se toman del ciclo por defecto de matplotlib (C0, C1, C2, ...)
COLORES_TENSION = {930: "C0", 1080: "C1", 1200: "C2"}  # azul, naranja, verde
COLOR_TENSION_OTRA = "C4"  # tensión no prevista
COLOR_LIMITES = "C3"  # rojo

# Se reduce el figsize para equipararlo a la Figura 1 (ajustado para la leyenda lateral)
# NOTA: todos los ejes de potencia se expresan en kW (se divide por 1000 al graficar;
# el modelo y los ajustes internos siguen calculándose en W).
fig2, ax2 = plt.subplots(figsize=(9, 6))

for v in sorted(df["Vdc"].unique()):
    subset = df[df["Vdc"] == v]
    color_v = COLORES_TENSION.get(v, COLOR_TENSION_OTRA)
    ax2.scatter(
        subset["Pdc"] / 1000,
        subset["Pac"] / 1000,
        color=color_v,
        alpha=1.0,  # sin transparencia
        s=50,  # tamaño del punto (área en puntos^2)
        label=f"Datos {v} V",
        edgecolors="none",
        zorder=2,
    )
    p_range = np.linspace(subset["Pdc"].min(), subset["Pdc"].max(), 1000)
    ax2.plot(
        p_range / 1000,
        v_predict_pvlib(p_range, v) / 1000,
        "--",
        color=color_v,
        linewidth=2,
        zorder=3,  # la curva ajustada queda por encima de los puntos
    )

# Fronteras óptimas calculadas por el optimizador global (convertidas a kW)
for idx, l in enumerate(limites[1:-1]):
    # Se añade la primera línea a la leyenda para identificar el umbral de los tramos
    if idx == 0:
        ax2.axvline(
            l / 1000,
            color=COLOR_LIMITES,
            linestyle="--",
            alpha=0.7,
            label="Límites de Tramo",
        )
    else:
        ax2.axvline(l / 1000, color=COLOR_LIMITES, linestyle="--", alpha=0.7)

ax2.set_xlabel("Potencia DC ($P_{dc}$) (kW)")
ax2.set_ylabel("Potencia AC ($P_{ac}$) (kW)")

# Ajuste de la leyenda lateral
ax2.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
ax2.grid(True, linestyle=":", alpha=0.6)

fig2.tight_layout()

# Almacenamiento de curvas en formatos de alta resolución
DIR_IMG = rutas.carpeta(rutas.IMAGENES / "equipos" / "inversor")
fig2.savefig(DIR_IMG / "ajuste_piecewise_inversor.pdf", dpi=300)
fig2.savefig(DIR_IMG / "ajuste_piecewise_inversor.png", dpi=300)

# =========================================================
# 5. CURVA DE EFICIENCIA DEL INVERSOR EN FUNCIÓN DE LA CARGA
# =========================================================
# Porcentaje de carga: Pdc / Pac_nominal
# Eficiencia: Pac / Pdc (calculada a partir del modelo piecewise ajustado)
#
# NOTA: se usa el valor de placa indicado (215 kW) para la potencia AC nominal
# de referencia. Si este valor difiere del PACO = config.P_ac_nominal_inv
# utilizado para calibrar el modelo Sandia, ajustar PAC_NOMINAL_REF_W para
# mantener la coherencia entre ambos.
PAC_NOMINAL_REF_W = 215_000  # 215 kW

fig3, ax3 = plt.subplots(figsize=(9, 6))

for v in sorted(df["Vdc"].unique()):
    subset = df[df["Vdc"] == v]
    p_range = np.linspace(subset["Pdc"].min(), subset["Pdc"].max(), 1000)
    p_range = p_range[p_range > 0]  # evitar división por cero en la eficiencia

    pac_modelo = v_predict_pvlib(p_range, v)

    carga_pct = (p_range / PAC_NOMINAL_REF_W) * 100
    eficiencia_pct = (pac_modelo / p_range) * 100

    ax3.plot(
        carga_pct,
        eficiencia_pct,
        color=COLORES_TENSION.get(v, COLOR_TENSION_OTRA),
        linewidth=2,
        label=f"{v} V",
    )

ax3.set_xlabel(r"Carga DC ($P_{dc}$ / $P_{ac,nom}$) (%)")
ax3.set_ylabel(r"Eficiencia ($P_{ac}$ / $P_{dc}$) (%)")
ax3.legend(title="Tensión DC", loc="lower right")
ax3.grid(True, linestyle=":", alpha=0.6)

fig3.tight_layout()

fig3.savefig(DIR_IMG / "eficiencia_vs_carga_inversor.pdf", dpi=300)
fig3.savefig(DIR_IMG / "eficiencia_vs_carga_inversor.png", dpi=300)

plt.show()

# =========================================================
# COMPUTO DE MÉTRICAS GLOBALES CONSOLIDADAS
# =========================================================
df["Pac_predicha"] = v_predict_pvlib(df["Pdc"].values, df["Vdc"].values)
metricas_nimbus = calcular_metricas(medida=df["Pac"], estimativo=df["Pac_predicha"])

print("\n" + "=" * 80)
print("EVALUACIÓN ESTADÍSTICA DEL MODELO NIMBUS (PLANTA PV)")
print("=" * 80)
print(f"Mean Bias Deviation (MBD)               : {metricas_nimbus['MBD']:.2f} W")
print(f"Root Mean Square Deviation (RMSD)       : {metricas_nimbus['RMSD']:.2f} W")
print(f"Relative Mean Bias Deviation (rMBD)     : {metricas_nimbus['rMBD']:.3f} %")
print(f"Relative Root Mean Square Error (rRMSD): {metricas_nimbus['rRMSD']:.3f} %")
print(f"Media de normalización                  : {metricas_nimbus['media']:.2f} W")
print("=" * 80 + "\n")
