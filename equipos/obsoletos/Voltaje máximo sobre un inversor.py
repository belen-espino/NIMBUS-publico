import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import EMPRESA
from config import NOMBRE_PLANTA

# =========================================================
# MODELO MPP - PLANTA PV (ANÁLISIS DE UMBRAL DC)
# =========================================================
import pandas as pd
import pvlib
from pvlib.location import Location
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# DICCIONARIO
import os

# Obtiene el directorio actual y sube un nivel (la carpeta raíz 'NIMBUS')

# Ahora sí, importa tu módulo
import config as config

# =========================================================


# =========================================================
# 1. CARGA DE DATOS
# =========================================================
file_name = rutas.DATOS / "Datos_2024" / f"{EMPRESA}_Inversores_2024_01_31.csv"

try:
    df = pd.read_csv(file_name, sep=";", decimal=",")
    df.columns = df.columns.str.strip()
    df["Fecha"] = pd.to_datetime(df["Fecha"], dayfirst=True)
    df.set_index("Fecha", inplace=True)
    print("Columnas cargadas correctamente.")
except Exception as e:
    print(f"Error al cargar el archivo: {e}")
    exit()

# =========================================================
# 2. MODELO DE TRACKERS
# =========================================================
location = Location(
    latitude=config.location["latitude"],
    longitude=config.location["longitude"],
    tz=config.location["tz"],
)
solar_pos = location.get_solarposition(times=df.index)

# BELU
pendiente_grados = 1.356
slope_azimuth = 15.1
axis_azimuth = 0
cross_axis_tilt = pvlib.tracking.calc_cross_axis_tilt(
    slope_azimuth, pendiente_grados, axis_azimuth, 0
)


tracker = pvlib.tracking.singleaxis(
    apparent_zenith=solar_pos.apparent_zenith,
    apparent_azimuth=solar_pos.azimuth,  # Belu usa solar_azimuth
    axis_tilt=pendiente_grados,
    axis_azimuth=axis_azimuth,
    max_angle=(-50, 50),
    backtrack=True,
    gcr=config.ancho_panel / config.separacion,
    cross_axis_tilt=cross_axis_tilt,
)

ghi_sensor = df[f"{NOMBRE_PLANTA} - Meteo CT1 - PIRANOMETRO NORTE (W/m2)"].clip(lower=0)
aoi = pvlib.irradiance.aoi(
    tracker["surface_tilt"],
    tracker["surface_azimuth"],
    solar_pos.apparent_zenith,
    solar_pos.azimuth,
)

poa_irrad = (ghi_sensor * np.cos(np.radians(aoi))).clip(lower=0)

# =========================================================
# 3. CÁLCULO DE MPP (TRINA VERTEX 555W)
# =========================================================
temp_cell = 25 + (poa_irrad / 800) * (45 - 20)

# Cálculo de parámetros físicos del módulo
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


cec_params = pvlib.pvsystem.calcparams_cec(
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

mpp_results = pvlib.pvsystem.max_power_point(*cec_params, method="newton")

# Escalamiento a nivel Inversor
VDC_sistema = mpp_results["v_mp"] * 36
PDC_sistema = mpp_results["p_mp"] * 36 * 13

# =========================================================
# 4. ANÁLISIS DE UMBRAL Y TENSIÓN MÁXIMA
# =========================================================
vdc_max_modulo = mpp_results["v_mp"].max()
VDCMAX_sistema = VDC_sistema.max()
fecha_vdc_max = VDC_sistema.idxmax()

# Análisis estadístico del umbral de 1200V
umbral = 1200
puntos_sobre_umbral = (VDC_sistema > umbral).sum()
porcentaje_operacion = (puntos_sobre_umbral / len(VDC_sistema)) * 100

print(f"\n--- ANÁLISIS DE TENSIÓN ---")
print(f"Vdc máximo módulo: {vdc_max_modulo:.2f} V")
print(f"Vdc máximo sistema (36 mod): {VDCMAX_sistema:.2f} V")
print(f"Ocurrió el día/hora: {fecha_vdc_max}")
print(f"\n--- EVALUACIÓN DE UMBRAL ({umbral}V) ---")
print(f"Puntos por encima del umbral: {puntos_sobre_umbral}")
print(f"Porcentaje de tiempo en zona de incertidumbre: {porcentaje_operacion:.2f}%")

# =========================================================
# 5. GRÁFICAS DE VALIDACIÓN
# =========================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

# Subplot 1: Serie temporal de Voltaje con Umbral
ax1.plot(VDC_sistema, color="tab:red", label="Vdc Simulada (String 36 mod)")
ax1.axhline(y=umbral, color="black", linestyle="--", label=f"Umbral Crítico {umbral}V")
ax1.set_title("Serie Temporal de Tensión DC")
ax1.set_ylabel("Voltaje [V]")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Subplot 2: Histograma para decidir el modelado
ax2.hist(VDC_sistema.dropna(), bins=50, color="skyblue", edgecolor="black", alpha=0.7)
ax2.axvline(x=umbral, color="red", linestyle="--", label="Corte propuesto")
ax2.set_title("Distribución de Tensiones (Frecuencia)")
ax2.set_xlabel("Voltaje Vdc [V]")
ax2.set_ylabel("Frecuencia (cantidad de datos)")
ax2.legend()
ax2.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()


# =========================================================
# MODELO MPP - PLANTA PV (ANÁLISIS ANUAL 2024)
# =========================================================
import pandas as pd
import pvlib
from pvlib.location import Location
import matplotlib.pyplot as plt
import numpy as np
import os
import glob

# =========================================================
# CONFIGURACIÓN DE ENTORNO
# =========================================================

import config as config

# =========================================================
# 1. PROCESAMIENTO ANUAL (CONSOLIDACIÓN DE DATOS)
# =========================================================
print("\n--- INICIANDO PROCESAMIENTO ANUAL ---")

ruta_datos = rutas.DATOS / "Datos_2024"
patron = os.path.join(ruta_datos, "*.csv")
archivos_anuales = glob.glob(patron)

if len(archivos_anuales) == 0:
    print("¡ERROR! No se encontraron archivos. Verifica la ruta.")
    sys.exit()

df_list = []
for archivo in archivos_anuales:
    print(f"Procesando: {os.path.basename(archivo)}")
    df_temp = pd.read_csv(archivo, sep=";", decimal=",", encoding="latin1")
    df_temp.columns = df_temp.columns.str.strip()
    df_temp["Fecha"] = pd.to_datetime(df_temp["Fecha"], dayfirst=True)
    df_list.append(df_temp)

df_year = pd.concat(df_list, ignore_index=True)
df_year.set_index("Fecha", inplace=True)
df_year.sort_index(inplace=True)
print("Consolidación exitosa.")

# =========================================================
# 2. MODELADO DE TRACKERS (PVLIB)
# =========================================================
location = Location(
    latitude=config.location["latitude"],
    longitude=config.location["longitude"],
    tz=config.location["tz"],
)

solar_pos = location.get_solarposition(times=df_year.index)

# Actualizado 'apparent_azimuth' a 'solar_azimuth' para evitar deprecation warning
tracker = pvlib.tracking.singleaxis(
    apparent_zenith=solar_pos.apparent_zenith,
    solar_azimuth=solar_pos.azimuth,
    axis_tilt=0,
    axis_azimuth=0,
    max_angle=60,
    backtrack=True,
    gcr=0.35,
)

ghi_sensor = df_year[f"{NOMBRE_PLANTA} - Meteo CT1 - PIRANOMETRO NORTE (W/m2)"].clip(lower=0)
aoi = pvlib.irradiance.aoi(
    tracker["surface_tilt"],
    tracker["surface_azimuth"],
    solar_pos.apparent_zenith,
    solar_pos.azimuth,
)

poa_irrad = (ghi_sensor * np.cos(np.radians(aoi))).clip(lower=0)

# =========================================================
# 3. CÁLCULO DE MPP (MODELO CEC)
# =========================================================
temp_cell = 25 + (poa_irrad / 800) * (45 - 20)

cec_params = pvlib.pvsystem.calcparams_cec(
    effective_irradiance=poa_irrad,
    temp_cell=temp_cell,
    alpha_sc=0.0074,
    a_ref=1.85,
    I_L_ref=18.5,
    I_o_ref=1e-9,
    R_sh_ref=300,
    R_s=0.2,
    Adjust=10,
)

mpp_results = pvlib.pvsystem.max_power_point(*cec_params, method="newton")
VDC_sistema = mpp_results["v_mp"] * 36

# =========================================================
# 4. ANÁLISIS ESTADÍSTICO DE UMBRAL
# =========================================================
umbral = 1200
puntos_sobre_umbral = (VDC_sistema > umbral).sum()
porcentaje_operacion = (puntos_sobre_umbral / len(VDC_sistema)) * 100

# Cálculo del momento exacto del máximo
fecha_max = VDC_sistema.idxmax()

print(f"\n--- RESULTADOS ANUALES ---")
print(f"Vdc máximo alcanzado: {VDC_sistema.max():.2f} V")
print(f"Ocurrió el día/hora: {fecha_max.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Puntos sobre umbral {umbral}V: {puntos_sobre_umbral}")
print(f"Porcentaje de tiempo en zona de riesgo: {porcentaje_operacion:.2f}%")

# =========================================================
# 5. VISUALIZACIÓN DE RESULTADOS
# =========================================================
plt.figure(figsize=(12, 6))
plt.hist(
    VDC_sistema.dropna(), bins=100, color="forestgreen", edgecolor="black", alpha=0.7
)
plt.axvline(x=umbral, color="red", linestyle="--", label=f"Umbral {umbral}V")
plt.title("Distribución Anual de Tensiones DC (Año 2024)")
plt.xlabel("Voltaje Vdc [V]")
plt.ylabel("Frecuencia (cantidad de registros)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
