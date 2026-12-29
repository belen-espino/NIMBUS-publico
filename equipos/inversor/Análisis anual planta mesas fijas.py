import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import os
import pandas as pd
import pvlib
from pvlib.location import Location
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# CONFIGURACIÓN DE ENTORNO Y RUTAS
# =========================================================

import config as config

# =========================================================
# 1. INGESTA DIRECTA DESDE EXCEL NATIVO (PLANTA DE MESAS FIJAS 2024)
# =========================================================
print("\n--- INICIANDO PROCESAMIENTO ANUAL (PLANTA DE MESAS FIJAS) ---")

# Nombre real de la planta de mesas fijas: Datos/privado.json
ruta_archivo = rutas.DATOS_PLANTAS_CUBICO / f"{config.NOMBRE_PLANTA_FIJA}_2024.xlsx"

if not os.path.exists(ruta_archivo):
    print(f"¡ERROR! No se encontró el archivo Excel en: {ruta_archivo}")
    sys.exit()

try:
    df_year = pd.read_excel(ruta_archivo, sheet_name=0, engine="openpyxl")

    # Limpieza estructural de espacios intercalados en las cabeceras
    df_year.columns = df_year.columns.str.replace(r"\s+", " ", regex=True).str.strip()

    # Conversión del vector temporal y establecimiento del índice
    df_year["Fecha"] = pd.to_datetime(df_year["Fecha"], dayfirst=False)
    df_year.set_index("Fecha", inplace=True)
    df_year.sort_index(inplace=True)

    print(f"--- CONSOLIDACIÓN EXITOSA: {len(df_year)} registros indexados ---")

except PermissionError:
    print(
        f"¡ERROR DE PERMISO!: El archivo '{os.path.basename(ruta_archivo)}' está bloqueado. Cerralo en Excel."
    )
    sys.exit()
except Exception as e:
    print(f"¡ERROR CRÍTICO! Fallo al procesar la matriz de Excel: {str(e)}")
    sys.exit()

# =========================================================
# 2. MODELADO GEOMÉTRICO ASTRONÓMICO
# =========================================================
location = Location(
    latitude=config.location["latitude"],
    longitude=config.location["longitude"],
    tz=config.location["tz"],
)
solar_pos = location.get_solarposition(times=df_year.index)

surface_tilt = config.mesa_fija["tilt"]
surface_azimuth = config.mesa_fija["azimuth"]

aoi = pvlib.irradiance.aoi(
    surface_tilt=surface_tilt,
    surface_azimuth=surface_azimuth,
    solar_zenith=solar_pos.zenith,
    solar_azimuth=solar_pos.azimuth,
)

# =========================================================
# 3. ESCISIÓN DE COMPONENTES (ERBS) Y TRANSPOSICIÓN DE RADIACIÓN
# =========================================================
col_ghi = "GHI"
col_tmod = "Tmod"

if col_ghi not in df_year.columns or col_tmod not in df_year.columns:
    print(
        f"¡ERROR! Las columnas '{col_ghi}' o '{col_tmod}' no coinciden con el archivo."
    )
    print("Columnas disponibles:", list(df_year.columns))
    sys.exit()

ghi_pure = df_year[col_ghi].clip(lower=0)
temp_cell = df_year[col_tmod]

# Determinación de la irradiancia extraterrestre normal
dni_extra = pvlib.irradiance.get_extra_radiation(df_year.index)

# CORRECCIÓN CRÍTICA: Se inyecta el índice temporal como tercer argumento posicional
componentes_erbs = pvlib.irradiance.erbs(ghi_pure, solar_pos.zenith, df_year.index)

# Transposición empleando los vectores artificiales calculados por el modelo de escisión
poa_calculada = pvlib.irradiance.get_total_irradiance(
    surface_tilt=surface_tilt,
    surface_azimuth=surface_azimuth,
    solar_zenith=solar_pos.zenith,
    solar_azimuth=solar_pos.azimuth,
    ghi=ghi_pure,
    dni=componentes_erbs["dni"],
    dhi=componentes_erbs["dhi"],
    dni_extra=dni_extra,
    model="isotropic",
)
poa_irrad = poa_calculada["poa_global"]

# =========================================================
# 4. FITTING DE PARÁMETROS CEC Y SIMULACIÓN DEL MPP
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

# Escalado eléctrico de Corriente Continua
VDC_fija = results["v_mp"] * 36
PDC_fija = results["p_mp"] * 36 * (config.specs_555.get("strings_paralelo", 10))

# =========================================================
# 5. ANÁLISIS ESTADÍSTICO DE OPERACIÓN DIURNA (Filtro > 1 kW)
# =========================================================
umbral_v = 1200
paco_nominal = 200000
p_min_operativa = 1000

p_50 = 0.50 * paco_nominal
p_80 = 0.80 * paco_nominal

df_activos = PDC_fija[PDC_fija > p_min_operativa]
total_activos = len(df_activos) if len(df_activos) > 0 else 1

v_max = VDC_fija.max()
f_v_max = VDC_fija.idxmax()
puntos_v = (VDC_fija > umbral_v).sum()
porcentaje_v = (puntos_v / len(VDC_fija)) * 100

p_max = PDC_fija.max()
f_p_max = PDC_fija.idxmax()

pts_0_50 = ((df_activos > p_min_operativa) & (df_activos <= p_50)).sum()
pts_50_80 = ((df_activos > p_50) & (df_activos <= p_80)).sum()
pts_80_plus = (df_activos > p_80).sum()

pct_0_50 = (pts_0_50 / total_activos) * 100
pct_50_80 = (pts_50_80 / total_activos) * 100
pct_80_plus = (pts_80_plus / total_activos) * 100

print(f"\n" + "=" * 55)
print(f"REPORTE ANUAL DE OPERACIÓN - PLANTA DE MESAS FIJAS")
print("=" * 55)
print(f"ANÁLISIS DE TENSIÓN DE ENTRADA DC:")
print(f"  -> Tensión máxima registrada: {v_max:.2f} V ({f_v_max})")
print(
    f"  -> Registros sobre umbral crítico ({umbral_v}V): {puntos_v} ({porcentaje_v:.2f}% del tiempo total)"
)
print(f"\nDISTRIBUCIÓN PERFIL DE CARGA (Filtro > 1 kW; Pdc Máx: {p_max/1000:.2f} kW):")
print(
    f"  -> Régimen de carga baja/media (1kW - 50% P_aco): {pct_0_50:.2f}% del tiempo operativo"
)
print(
    f"  -> Régimen de carga alta       (50 - 80% P_aco): {pct_50_80:.2f}% del tiempo operativo"
)
print(
    f"  -> Régimen de extrema inyección (> 80% P_aco)   : {pct_80_plus:.2f}% del tiempo operativo"
)

# =========================================================
# 6. VISUALIZACIÓN GRÁFICA DE DISTRIBUCIONES
# =========================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

ax1.hist(
    VDC_fija.dropna(),
    bins=100,
    alpha=0.6,
    label="Planta de mesas fijas",
    color="darkorange",
    edgecolor="black",
)
ax1.axvline(
    x=umbral_v, color="red", linestyle="--", label=f"Umbral Técnico ({umbral_v}V)"
)
ax1.set_title("Distribución de Tensión en Corriente Continua")
ax1.set_xlabel("Voltaje Vdc [V]")
ax1.set_ylabel("Frecuencia")
ax1.legend()
ax1.grid(True, alpha=0.2)

df_p_graficar = PDC_fija[PDC_fija > p_min_operativa].dropna() / 1000
ax2.hist(
    df_p_graficar,
    bins=100,
    alpha=0.6,
    label="Planta de mesas fijas",
    color="forestgreen",
    edgecolor="black",
)
ax2.axvline(
    x=p_50 / 1000,
    color="gold",
    linestyle=":",
    linewidth=2,
    label=f"50% $P_{{ACO}}$ ({p_50/1000:.0f} kW)",
)
ax2.axvline(
    x=p_80 / 1000,
    color="crimson",
    linestyle="-.",
    linewidth=2,
    label=f"80% $P_{{ACO}}$ ({p_80/1000:.0f} kW)",
)
ax2.set_title("Perfil de Carga Activa Inyectada")
ax2.set_xlabel("Potencia Pdc [kW]")
ax2.set_ylabel("Frecuencia")
ax2.legend()
ax2.grid(True, alpha=0.2)

plt.tight_layout()
plt.show()
