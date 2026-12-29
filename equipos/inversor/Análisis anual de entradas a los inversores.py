import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import os
import glob
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pvlib
from pvlib.location import Location


import config as config

# Importación directa de las funciones modulares del proyecto
from equipos.utils.utils_equipos import (
    simular_mpp_modulo_cec,
    evaluar_inversor_escalar,
)

# =========================================================
# 1. PROCESAMIENTO ANUAL (CONSOLIDACIÓN DE EXCEL)
# =========================================================
print("\n--- INICIANDO PROCESAMIENTO ANUAL (ARCHIVOS EXCEL) ---")
# Reportes anuales de inversores (VDC y PDC) en Excel
ruta_datos = rutas.DATOS / "Solares_2024"
patron = os.path.join(ruta_datos, "*.XLSX")
archivos_anuales = glob.glob(patron)

if len(archivos_anuales) == 0:
    print(f"¡ERROR! No se encontraron archivos Excel en {ruta_datos}.")
    sys.exit()

df_list = [pd.read_excel(archivo) for archivo in archivos_anuales]
for df_temp in df_list:
    df_temp.columns = df_temp.columns.str.strip()
    df_temp["Fecha"] = pd.to_datetime(df_temp["Fecha"], dayfirst=True)

df_year = pd.concat(df_list, ignore_index=True).set_index("Fecha").sort_index()

# =========================================================
# 2. MODELADO DE POSICIÓN SOLAR Y TRACKERS
# =========================================================
location = Location(
    latitude=config.location["latitude"],
    longitude=config.location["longitude"],
    tz=config.location["tz"],
)
solar_pos = location.get_solarposition(times=df_year.index)

# ---------------------------------------------------------
# Filtro de noche / bajo ángulo solar (mismo criterio usado
# para el análisis de GHI: cos(cenit) < LIM_COSZ)
# Se usa apparent_zenith (corregido por refracción atmosférica)
# en vez de zenith "true" para mayor precisión cerca del horizonte.
# ---------------------------------------------------------
LIM_COSZ = 0.1219  # cos(83°) aprox.; cenit >= 90° es noche astronómica estricta
cos_z = np.cos(np.radians(solar_pos["apparent_zenith"]))
mask_noche = cos_z < LIM_COSZ  # True = noche / sol muy bajo -> se descarta

print(
    f"Filtro de noche/bajo ángulo solar (cos_z < {LIM_COSZ}): "
    f"se excluyen {mask_noche.sum()} de {len(mask_noche)} registros "
    f"({mask_noche.mean() * 100:.2f}% del total)."
)

# Parámetros cinemáticos y de seguimiento (Estructura de soporte)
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


# =========================================================
# 3. EJECUCIÓN DEL MODELO ELÉCTRICO POR CT
# =========================================================
def calcular_operacion_mpp_ct(col_irrad, col_temp, tipo_modulo="555"):
    """Calcula la tensión (Vdc) y potencia (Pdc) escaladas para el arreglo de un CT.

    Los registros nocturnos / de bajo ángulo solar (mask_noche) se descartan
    ANTES de correr el modelo eléctrico, quedando como NaN. De esa forma no
    contaminan los histogramas ni las estadísticas de régimen de carga.
    """
    poa_irrad = df_year[col_irrad].copy()
    temp_cell = df_year[col_temp].copy()

    # Enmascarar noche / bajo ángulo solar (alineado por índice con df_year)
    poa_irrad[mask_noche] = np.nan
    temp_cell[mask_noche] = np.nan

    # Corrección: Llamada directa a la función importada sin objeto intermedio
    results = simular_mpp_modulo_cec(poa_irrad, temp_cell, tipo_modulo=tipo_modulo)

    # Selección dinámica de especificaciones desde el módulo config
    specs = config.specs_555 if tipo_modulo == "555" else config.specs_550
    strings_paralelo = specs.get("strings_paralelo", 10)

    # Escalado eléctrico del arreglo fotovoltaico acoplado por CT (36 módulos en serie)
    vdc_escalado = results["v_mp"] * 36
    pdc_escalada = results["p_mp"] * 36 * strings_paralelo

    return vdc_escalado, pdc_escalada


# ---------------------------------------------------------
# Canal de irradiancia por CT: se promedian los piranómetros
# NORTE y SUR cuando ambos están disponibles en los datos, para
# compensar diferencias de sombreado/orientación entre extremos
# de la estructura. Si un centro solo cuenta con un piranómetro,
# se usa ese directamente (quedando registrado por consola).
# ---------------------------------------------------------
def obtener_columna_irradiancia(centro):
    col_norte = f"{NOMBRE_PLANTA} - Meteo {centro} - PIRANOMETRO NORTE (W/m2)"
    col_sur = f"{NOMBRE_PLANTA} - Meteo {centro} - PIRANOMETRO SUR (W/m2)"

    tiene_norte = col_norte in df_year.columns
    tiene_sur = col_sur in df_year.columns

    if tiene_norte and tiene_sur:
        col_promedio = f"{NOMBRE_PLANTA} - Meteo {centro} - PIRANOMETRO PROMEDIO (W/m2)"
        df_year[col_promedio] = df_year[[col_norte, col_sur]].mean(axis=1)
        print(f"{centro}: irradiancia = promedio(PIRANOMETRO NORTE, PIRANOMETRO SUR).")
        return col_promedio
    elif tiene_norte:
        print(f"{centro}: no se encontró columna SUR; se usa solo PIRANOMETRO NORTE.")
        return col_norte
    elif tiene_sur:
        print(f"{centro}: no se encontró columna NORTE; se usa solo PIRANOMETRO SUR.")
        return col_sur
    else:
        raise KeyError(
            f"No se encontraron columnas de piranómetro (NORTE/SUR) para {centro}."
        )


# Canales SCADA de adquisición de datos para cada Centro de Transformación
cols_ct1 = (
    obtener_columna_irradiancia("CT1"),
    f"{NOMBRE_PLANTA} - Meteo CT1 - SENSOR TEMPERATURA DE CELDA MEDIO (ºC)",
)
cols_ct2 = (
    obtener_columna_irradiancia("CT2"),
    f"{NOMBRE_PLANTA} - Meteo CT2 - SENSOR TEMPERATURA DE CELDA MEDIO (ºC)",
)

# Ejecución del cálculo para ambos frentes de la planta
VDC_ct1, PDC_ct1 = calcular_operacion_mpp_ct(*cols_ct1, tipo_modulo="555")
VDC_ct2, PDC_ct2 = calcular_operacion_mpp_ct(*cols_ct2, tipo_modulo="550")

# =========================================================
# 4. ANÁLISIS DE RESULTADOS Y LÍMITES DE CARGA
# =========================================================
umbral_v = 1200
paco_nominal = 200000
p_50, p_80 = 0.50 * paco_nominal, 0.80 * paco_nominal


def imprimir_reporte_extendido(nombre, vdc_serie, pdc_serie):
    df_activos = pdc_serie[pdc_serie > 0]
    total_activos = max(len(df_activos), 1)

    # Base de tiempo "diurno" (excluye la noche ya filtrada como NaN),
    # para que los porcentajes de tensión sean sobre horas con sol real.
    vdc_diurno = vdc_serie.dropna()
    total_diurno = max(len(vdc_diurno), 1)

    pts_0_50 = ((df_activos > 0) & (df_activos <= p_50)).sum()
    pts_50_80 = ((df_activos > p_50) & (df_activos <= p_80)).sum()
    pts_80_plus = (df_activos > p_80).sum()

    print(f"\n" + "=" * 50)
    print(f"REPORTE DE OPERACIÓN Y PERFILES DE CARGA - {nombre}")
    print("=" * 50)
    print(f"ANÁLISIS DE TENSIÓN DC (Umbral crítico: {umbral_v} V):")
    print(
        f"  -> Tensión máxima registrada: {vdc_serie.max():.2f} V ({vdc_serie.idxmax()})"
    )
    print(
        f"  -> Registros sobre umbral: {(vdc_diurno > umbral_v).sum()} "
        f"({(vdc_diurno > umbral_v).sum() / total_diurno * 100:.2f}% del tiempo diurno)"
    )
    print(
        f"\nANÁLISIS DISTRIBUTIVO DE POTENCIA DC (Pdc Máx: {pdc_serie.max()/1000:.2f} kW):"
    )
    print(
        f"  -> Régimen de carga baja/media (0 - 50% P_aco) : {pts_0_50 / total_activos * 100:.2f}% del tiempo operativo"
    )
    print(
        f"  -> Régimen de carga alta       (50 - 80% P_aco): {pts_50_80 / total_activos * 100:.2f}% del tiempo operativo"
    )
    print(
        f"  -> Régimen de extrema inyección (> 80% P_aco)   : {pts_80_plus / total_activos * 100:.2f}% del tiempo operativo"
    )


imprimir_reporte_extendido("CT1", VDC_ct1, PDC_ct1)
imprimir_reporte_extendido("CT2", VDC_ct2, PDC_ct2)

# =========================================================
# 5. GENERACIÓN DE GRÁFICOS
# =========================================================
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
COLOR_CT1 = "C0"  # azul
COLOR_CT2 = "C1"  # naranja
COLOR_P50 = "C2"  # verde
COLOR_UMBRAL = "C3"  # rojo
COLOR_P80 = "C4"  # violeta

# FIGURA 1: Histograma de Tensiones DC
# NOTA: .dropna() ya excluye los registros nocturnos, que quedaron como NaN
# desde calcular_operacion_mpp_ct().
fig1, ax1 = plt.subplots(figsize=(8, 5.5))
ax1.hist(
    VDC_ct1.dropna(),
    bins=100,
    alpha=0.5,
    label="CT1",
    color=COLOR_CT1,
    edgecolor="black",
)
ax1.hist(
    VDC_ct2.dropna(),
    bins=100,
    alpha=0.5,
    label="CT2",
    color=COLOR_CT2,
    edgecolor="black",
)
ax1.axvline(
    x=umbral_v,
    color=COLOR_UMBRAL,
    linestyle="--",
    linewidth=1.5,
    label=f"Umbral ({umbral_v} V)",
)
# ax1.set_title("Distribución de Tensiones de Operación Continuas ($V_{DC}$)")
ax1.set_xlabel("Voltaje en Bornes de Continua $V_{DC}$ (V)")
ax1.set_ylabel("Frecuencia Absoluta (Registros)")
ax1.legend(loc="upper center")
ax1.grid(True, linestyle=":", alpha=0.6)
fig1.tight_layout()
DIR_IMG = rutas.carpeta(rutas.IMAGENES / "equipos" / "inversor")
fig1.savefig(DIR_IMG / "distribucion_tensiones_dc.pdf", dpi=300)
fig1.savefig(DIR_IMG / "distribucion_tensiones_dc.png", dpi=300)

# FIGURA 2: Histograma de Potencias Activas DC
fig2, ax2 = plt.subplots(figsize=(8, 5.5))
ax2.hist(
    PDC_ct1[PDC_ct1 > 0].dropna() / 1000,
    bins=100,
    alpha=0.5,
    label="CT1 (Inversor Norte)",
    color=COLOR_CT1,
    edgecolor="black",
)
ax2.hist(
    PDC_ct2[PDC_ct2 > 0].dropna() / 1000,
    bins=100,
    alpha=0.5,
    label="CT2 (Inversor Sur)",
    color=COLOR_CT2,
    edgecolor="black",
)
ax2.axvline(
    x=p_50 / 1000,
    color=COLOR_P50,
    linestyle=":",
    linewidth=1.5,
    label=r"Umbral Carga Media (50 % $P_{ACO}$)",
)
ax2.axvline(
    x=p_80 / 1000,
    color=COLOR_P80,
    linestyle="-.",
    linewidth=1.5,
    label=r"Umbral Inyección Extrema (80 % $P_{ACO}$)",
)
# ax2.set_title("Perfiles de Densidad de Potencia Activa Continua ($P_{DC}$)")
ax2.set_xlabel("Potencia Activa en Bornes de Continua $P_{DC}$ (kW)")
ax2.set_ylabel("Frecuencia Absoluta (Registros)")
ax2.legend(loc="upper right")
ax2.grid(True, linestyle=":", alpha=0.6)
fig2.tight_layout()
fig2.savefig(DIR_IMG / "distribucion_potencia_dc.pdf", dpi=300)
fig2.savefig(DIR_IMG / "distribucion_potencia_dc.png", dpi=300)

# FIGURA 3: Zoom del histograma de Tensiones DC en el rango 800-1250 V
# Se recalcula el histograma solo con los datos dentro del rango de interés,
# para que el eje Y quede ajustado a las frecuencias reales de esa zona
# (y no a la escala general dominada por el pico principal de la Figura 1).
zoom_min, zoom_max = 800, 1250

vdc1_zoom = VDC_ct1.dropna()
vdc1_zoom = vdc1_zoom[(vdc1_zoom >= zoom_min) & (vdc1_zoom <= zoom_max)]
vdc2_zoom = VDC_ct2.dropna()
vdc2_zoom = vdc2_zoom[(vdc2_zoom >= zoom_min) & (vdc2_zoom <= zoom_max)]

fig3, ax3 = plt.subplots(figsize=(8, 5.5))
counts1, bins1, _ = ax3.hist(
    vdc1_zoom,
    bins=100,
    range=(zoom_min, zoom_max),
    alpha=0.5,
    label="CT1",
    color=COLOR_CT1,
    edgecolor="black",
)
counts2, bins2, _ = ax3.hist(
    vdc2_zoom,
    bins=100,
    range=(zoom_min, zoom_max),
    alpha=0.5,
    label="CT2",
    color=COLOR_CT2,
    edgecolor="black",
)

# Solo se dibuja la línea de umbral si cae dentro del rango de zoom
if zoom_min <= umbral_v <= zoom_max:
    ax3.axvline(
        x=umbral_v,
        color=COLOR_UMBRAL,
        linestyle="--",
        linewidth=1.5,
        label=f"Umbral ({umbral_v} V)",
    )

# Ajuste del eje Y según las frecuencias máximas encontradas en el rango
max_count_zoom = max(counts1.max(), counts2.max())
ax3.set_xlim(zoom_min, zoom_max)
ax3.set_ylim(0, max_count_zoom * 1.1 if max_count_zoom > 0 else 1)

# ax3.set_title(f"Distribución de Tensiones DC - Zoom ({zoom_min}-{zoom_max}) V")
ax3.set_xlabel("Voltaje en Bornes de Continua $V_{DC}$ (V)")
ax3.set_ylabel("Frecuencia Absoluta (Registros)")
ax3.legend(loc="upper left")
ax3.grid(True, linestyle=":", alpha=0.6)
fig3.tight_layout()
fig3.savefig(DIR_IMG / "distribucion_tensiones_dc_zoom.pdf", dpi=300)
fig3.savefig(DIR_IMG / "distribucion_tensiones_dc_zoom.png", dpi=300)

plt.show()
