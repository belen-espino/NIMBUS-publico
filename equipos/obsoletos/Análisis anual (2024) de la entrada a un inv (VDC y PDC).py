import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import pandas as pd
import pvlib
from pvlib.location import Location
import matplotlib.pyplot as plt
import numpy as np
import os
import glob

# =========================================================
# CONFIGURACIÓN DE ENTORNO Y RUTAS
# =========================================================

import config as config

# =========================================================
# 1. PROCESAMIENTO ANUAL (CONSOLIDACIÓN DE EXCEL)
# =========================================================
print("\n--- INICIANDO PROCESAMIENTO ANUAL (ARCHIVOS EXCEL) ---")

ruta_datos = rutas.DATOS / "Solares_2024"
patron = os.path.join(ruta_datos, "*.XLSX")
archivos_anuales = glob.glob(patron)

if len(archivos_anuales) == 0:
    print(f"¡ERROR! No se encontraron archivos Excel en {ruta_datos}.")
    sys.exit()

df_list = []
for archivo in archivos_anuales:
    df_temp = pd.read_excel(archivo)
    df_temp.columns = df_temp.columns.str.strip()
    df_temp["Fecha"] = pd.to_datetime(df_temp["Fecha"], dayfirst=True)
    df_list.append(df_temp)

df_year = pd.concat(df_list, ignore_index=True)
df_year.set_index("Fecha", inplace=True)
df_year.sort_index(inplace=True)

# =========================================================
# 2. MODELADO DE POSICIÓN SOLAR Y TRACKERS
# =========================================================
location = Location(
    latitude=config.location["latitude"],
    longitude=config.location["longitude"],
    tz=config.location["tz"],
)
solar_pos = location.get_solarposition(times=df_year.index)

# Parámetros de seguimiento (Belu)
pendiente_grados = 1.356
slope_azimuth = 15.1
axis_azimuth = 0
cross_axis_tilt = pvlib.tracking.calc_cross_axis_tilt(
    slope_azimuth, pendiente_grados, axis_azimuth, 0
)

tracker = pvlib.tracking.singleaxis(
    apparent_zenith=solar_pos.apparent_zenith,
    solar_azimuth=solar_pos.azimuth,
    axis_tilt=pendiente_grados,
    axis_azimuth=axis_azimuth,
    max_angle=(-50, 50),
    backtrack=True,
    gcr=config.ancho_panel / config.separacion,
    cross_axis_tilt=cross_axis_tilt,
)

aoi = pvlib.irradiance.aoi(
    tracker["surface_tilt"],
    tracker["surface_azimuth"],
    solar_pos.apparent_zenith,
    solar_pos.azimuth,
)

# =========================================================
# 3. CÁLCULO DE PARÁMETROS FÍSICOS (COMÚN A AMBOS CT)
# =========================================================
I_L_ref, I_o_ref, R_s, R_sh_ref, a_ref, Adjust = pvlib.ivtools.sdm.fit_cec_sam(
    celltype=config.specs_555["celltype"],
    v_mp=config.specs_555["v_mp"],
    i_mp=config.specs_555["i_mp"],
    v_oc=config.specs_555["v_oc"],
    i_sc=config.specs_555["i_sc"],
    alpha_sc=config.specs_555["alpha_sc"],
    beta_voc=config.specs_555["beta_voc"],
    gamma_pmp=config.specs_555["gamma_pmp"],
    cells_in_series=config.specs_555["cells_in_series"],
    temp_ref=config.specs_555["temp_ref"],
)


def calcular_operacion_mpp_ct(col_irrad, col_temp):
    """Calcula la tensión (Vdc) y la potencia (Pdc) para un centro de transformación"""
    poa_irrad = df_year[col_irrad].clip(lower=0)
    temp_cell = df_year[col_temp]

    params = pvlib.pvsystem.calcparams_cec(
        effective_irradiance=poa_irrad,
        temp_cell=temp_cell,
        alpha_sc=config.specs_555["alpha_sc"],
        a_ref=a_ref,
        I_L_ref=I_L_ref,
        I_o_ref=I_o_ref,
        R_sh_ref=R_sh_ref,
        R_s=R_s,
        Adjust=Adjust,
    )
    results = pvlib.pvsystem.max_power_point(*params, method="newton")

    # Escalado eléctrico del arreglo fotovoltaico acoplado por CT
    vdc_escalado = results["v_mp"] * 36
    pdc_escalada = results["p_mp"] * 36 * (config.specs_555.get("strings_paralelo", 10))

    return vdc_escalado, pdc_escalada


# =========================================================
# 4. EJECUCIÓN PARA CT1 Y CT2
# =========================================================
cols_ct1 = (
    f"{NOMBRE_PLANTA} - Meteo CT1 - PIRANOMETRO NORTE (W/m2)",
    f"{NOMBRE_PLANTA} - Meteo CT1 - SENSOR TEMPERATURA DE CELDA MEDIO (ºC)",
)

cols_ct2 = (
    f"{NOMBRE_PLANTA} - Meteo CT2 - PIRANOMETRO NORTE (W/m2)",
    f"{NOMBRE_PLANTA} - Meteo CT2 - SENSOR TEMPERATURA DE CELDA MEDIO (ºC)",
)

VDC_ct1, PDC_ct1 = calcular_operacion_mpp_ct(*cols_ct1)
VDC_ct2, PDC_ct2 = calcular_operacion_mpp_ct(*cols_ct2)

# =========================================================
# 5. ANÁLISIS DE RESULTADOS Y LÍMITES DE CARGA
# =========================================================
umbral_v = 1200
paco_nominal = 200000

# Umbrales absolutos de potencia en Vatios
p_50 = 0.50 * paco_nominal  # 100,000 W
p_80 = 0.80 * paco_nominal  # 160,000 W


def imprimir_reporte_extendido(nombre, vdc_serie, pdc_serie):
    # Evaluación de Tensión
    v_max = vdc_serie.max()
    f_v_max = vdc_serie.idxmax()
    puntos_v = (vdc_serie > umbral_v).sum()
    porcentaje_v = (puntos_v / len(vdc_serie)) * 100

    # Clasificación por intervalos de potencia (Filtrando registros nocturnos Pdc > 0)
    df_activos = pdc_serie[pdc_serie > 0]
    total_activos = len(df_activos) if len(df_activos) > 0 else 1

    p_max = pdc_serie.max()
    f_p_max = pdc_serie.idxmax()

    pts_0_50 = ((df_activos > 0) & (df_activos <= p_50)).sum()
    pts_50_80 = ((df_activos > p_50) & (df_activos <= p_80)).sum()
    pts_80_plus = (df_activos > p_80).sum()

    pct_0_50 = (pts_0_50 / total_activos) * 100
    pct_50_80 = (pts_50_80 / total_activos) * 100
    pct_80_plus = (pts_80_plus / total_activos) * 100

    print(f"\n" + "=" * 50)
    print(f"REPORTE DE OPERACIÓN Y PERFILES DE CARGA - {nombre}")
    print("=" * 50)
    print(f"ANÁLISIS DE TENSIÓN DC (Umbral crítico: {umbral_v} V):")
    print(f"  -> Tensión máxima registrada: {v_max:.2f} V ({f_v_max})")
    print(
        f"  -> Registros sobre umbral: {puntos_v} ({porcentaje_v:.2f}% del tiempo total)"
    )
    print(f"\nANÁLISIS DISTRIBUTIVO DE POTENCIA DC (Pdc Máx: {p_max/1000:.2f} kW):")
    print(
        f"  -> Régimen de carga baja/media (0 - 50% P_aco) : {pct_0_50:.2f}% del tiempo operativo"
    )
    print(
        f"  -> Régimen de carga alta       (50 - 80% P_aco): {pct_50_80:.2f}% del tiempo operativo"
    )
    print(
        f"  -> Régimen de extrema inyección (> 80% P_aco)   : {pct_80_plus:.2f}% del tiempo operativo"
    )


imprimir_reporte_extendido("CT1", VDC_ct1, PDC_ct1)
imprimir_reporte_extendido("CT2", VDC_ct2, PDC_ct2)

# =========================================================
# 6. VISUALIZACIÓN COMPARATIVA MULTI-PANEL
# =========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Subplot 1: Histograma de Tensiones (Vdc)
ax1.hist(
    VDC_ct1.dropna(),
    bins=100,
    alpha=0.5,
    label="CT1",
    color="orange",
    edgecolor="black",
)
ax1.hist(
    VDC_ct2.dropna(), bins=100, alpha=0.5, label="CT2", color="blue", edgecolor="black"
)
ax1.axvline(x=umbral_v, color="red", linestyle="--", label=f"Umbral {umbral_v}V")
ax1.set_title("Distribución de Tensiones DC (CT1 vs CT2)")
ax1.set_xlabel("Voltaje Vdc [V]")
ax1.set_ylabel("Frecuencia")
ax1.legend()
ax1.grid(True, alpha=0.2)

# Subplot 2: Histograma de Potencias (Pdc) con las divisiones por intervalos
ax2.hist(
    PDC_ct1[PDC_ct1 > 0].dropna() / 1000,
    bins=100,
    alpha=0.5,
    label="CT1",
    color="orange",
    edgecolor="black",
)
ax2.hist(
    PDC_ct2[PDC_ct2 > 0].dropna() / 1000,
    bins=100,
    alpha=0.5,
    label="CT2",
    color="blue",
    edgecolor="black",
)

# Líneas divisoras de intervalos operacionales
ax2.axvline(
    x=p_50 / 1000,
    color="green",
    linestyle=":",
    label=f"50% $P_{{ACO}}$ ({p_50/1000:.0f} kW)",
)
ax2.axvline(
    x=p_80 / 1000,
    color="purple",
    linestyle="-.",
    label=f"80% $P_{{ACO}}$ ({p_80/1000:.0f} kW)",
)

ax2.set_title("Distribución de Potencia DC Activa (Solo horas de sol)")
ax2.set_xlabel("Potencia Pdc [kW]")
ax2.set_ylabel("Frecuencia")
ax2.legend()
ax2.grid(True, alpha=0.2)

plt.tight_layout()
plt.show()
