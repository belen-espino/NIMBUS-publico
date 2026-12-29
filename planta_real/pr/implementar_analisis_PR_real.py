import sys
from pathlib import Path

sys.path.insert(0,
                str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import config
from equipos.utils.utils_equipos import simular_temp_cell
from modelo_planta.planta_completa import planta_completa
from recurso_solar.utils.utils_general import calcular_metricas
from modelo_planta.planta_completa_ajuste_cuadratico import aplicar_ajuste_cuadratico

ajuste = True

# Tamaños por defecto de las figuras
plt.rcParams.update({
    "font.size": 13,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
})

# =============================================================================
# 1. CONFIGURACIÓN DE RUTAS DE ACCESO Y CARPETAS DE SALIDA
# =============================================================================
ruta_ghi = rutas.DATOS_PROCESADOS / "GHI_filtrada_completada_promedio.csv"
ruta_temp = rutas.TEMPERATURAS
ruta_potencia = rutas.DATOS_PROCESADOS / "potencia_activa_exportada.csv"
ruta_eliminados = rutas.DATOS_PROCESADOS / "eliminados_bandas_v3.csv"

# Carpetas de salida para gráficos y archivo CSV
dir_img = rutas.carpeta(rutas.IMAGENES / "planta_real" / "pr")
dir_res = rutas.carpeta(rutas.RESULTADOS / "planta_real" / "pr")

# Carga del registro de marcas de tiempo a descartar
df_eliminados = pd.read_csv(ruta_eliminados, index_col=0)
idx_eliminados = pd.to_datetime(df_eliminados.index)

# =============================================================================
# 2. CARGA Y HOMOGENIZACIÓN DE SERIES TEMPORALES
# =============================================================================
# 'ghi' como Series (1D) con el nombre exacto que requiere el modelo
ghi_df = pd.read_csv(ruta_ghi, index_col=0)
ghi_df.index = pd.to_datetime(ghi_df.index)
ghi = ghi_df.iloc[:, 0]
ghi.name = "GHI(W/m2)"

df_temp = pd.read_csv(ruta_temp, index_col=0)
df_temp.index = pd.to_datetime(df_temp.index)

col_ct1 = f"{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)"
col_ct2 = f"{NOMBRE_PLANTA} - Meteo CT2 - METEO TEMPERATURA AMBIENTE (ºC)"

# Reemplazo de ceros anómalos por NaN
df_temp[col_ct1] = df_temp[col_ct1].replace(0, np.nan)
df_temp[col_ct2] = df_temp[col_ct2].replace(0, np.nan)

# Promedio nativo en Pandas (omite NaN, mantiene el índice)
temp = df_temp[[col_ct1, col_ct2]].mean(axis=1)

# Resampleo a 10 min sobre la serie continua (sin dropna previo)
temp = temp.resample("10min", label="right", closed="right").mean()

# Homogenización de series temporales por intersección de índices
idx_comun = ghi.index.intersection(temp.index)
ghi = ghi.loc[idx_comun]
temp = temp.loc[idx_comun]

# --- Filtro: descartar instantes con GHI > 0 y temperatura faltante ---
mask_excluir = (ghi > 0) & temp.isna()
idx_temp_faltante = ghi.index[mask_excluir]

n_excluidos = len(idx_temp_faltante)
print(f"[!] Excluyendo {n_excluidos} de {len(ghi)} registros con GHI > 0 "
      f"y temperatura faltante ({100 * n_excluidos / len(ghi):.2f} %)")

ghi = ghi.drop(index=idx_temp_faltante, errors="ignore")
temp = temp.drop(index=idx_temp_faltante, errors="ignore")

# =============================================================================
# 3. CARGA Y PROCESAMIENTO DE POTENCIA ACTIVA
# =============================================================================
df_pot = pd.read_csv(ruta_potencia, index_col=0)
df_pot.index = pd.to_datetime(df_pot.index)
df_pot = df_pot.drop(index=idx_eliminados, errors="ignore")

col_pot = f"{NOMBRE_PLANTA} - Meter Satec PPC - POTENCIA ACTIVA EXPORTADA (kW)"
pot = df_pot[col_pot].resample("10min", label="right", closed="right").mean()

# =============================================================================
# 4. EJECUCIÓN DEL MODELO Y SINCRONIZACIÓN
# =============================================================================
ghi_input = ghi.to_frame(name="GHI(W/m2)")

# Ejecución del modelo de planta
df_res_planta = planta_completa(ghi_input, temp.squeeze())

# Potencia neta simulada de W a kW
pac = df_res_planta["P_Neta_W"] / 1000.0  # (kW)
if ajuste:
    pac = aplicar_ajuste_cuadratico(pac)
    pr_estacional = "pr_estacional_ajuste.png"
    pr_mensual = "pr_mensual_ajuste.png"
    metricas = "metricas_pr_mensual_y_estacional_ajuste.csv"
else:
    pr_estacional = "pr_estacional.png"
    pr_mensual = "pr_mensual.png"
    metricas = "metricas_pr_mensual_y_estacional.csv"

# Asegurar dimensión 1D
pot = pot.squeeze()
pac = pac.squeeze()

# Intersección de índices
idx_sincro = pot.index.intersection(pac.index)

# Alineación estricta y eliminación de registros incompletos
df_sincro = pd.concat({
    "pot": pot.loc[idx_sincro],
    "pac": pac.loc[idx_sincro]
},
                      axis=1).dropna()

pot_filtrada = df_sincro["pot"]
pac_filtrada = df_sincro["pac"]
idx_limpio = df_sincro.index

# Re-alineación del perfil de irradiancia GTI y temperatura ambiente
gti = df_res_planta.loc[idx_limpio, "GTI_Wm2"]
temp_sincro = temp.loc[idx_limpio]

# Métricas estadísticas globales de validación
metricas_planta = calcular_metricas(pot_filtrada, pac_filtrada)

print("\n=======================================================")
print("MÉTRICAS PLANTA: DATOS MEDIDOS VS MODELO")
print("=======================================================")
for k, v in metricas_planta.items():
    print(f"{k}: {v:.6f}")

# =============================================================================
# 5. CÁLCULO DE TEMPERATURA DE MÓDULO Y MATRIZ DE ENERGÍA DE REFERENCIA
# =============================================================================
DT_HORAS = 10.0 / 60.0  # Paso de integración (10 min) (h)
P_STC = 13346.28  # Potencia pico total instalada en STC (kW)
G_STC = 1000.0  # Irradiancia STC de referencia (W/m²)
GAMMA = config.specs_555[
    "gamma_pmp"] / 100.0  # Coeficiente de temperatura (1/°C)

# Temperatura de módulo instantánea (°C)
t_mod = simular_temp_cell(gti, temp_sincro, tipo_modulo="555")

# Factor de corrección por temperatura respecto a 25 °C.
# De noche (GTI = 0) la temperatura puede ser NaN por el filtro anterior; ahí la
# energía teórica es 0, así que se usa factor 1.0 para que las sumas STC y 25 °C
# se hagan sobre exactamente los mismos instantes.
c_k25 = (1.0 + GAMMA * (t_mod - 25.0)).fillna(1.0)

df_pr = pd.DataFrame(
    {
        "P_med": pot_filtrada,
        "P_mod": pac_filtrada,
        "GTI": gti,
        "T_mod": t_mod,
        "C_k25": c_k25,
    },
    index=idx_limpio,
)

# Filtrado por umbral de irradiancia (IEC 61724) - desactivado, igual que en implementar_planta
# df_pr = df_pr[df_pr["GTI"] >= 100.0]

# Integración energética en cada intervalo de 10 min (kWh)
df_pr["E_med_kWh"] = df_pr["P_med"] * DT_HORAS
df_pr["E_mod_kWh"] = df_pr["P_mod"] * DT_HORAS
df_pr["E_teorica_stc_kWh"] = (df_pr["GTI"] / G_STC) * P_STC * DT_HORAS
df_pr["E_teorica_25C_kWh"] = df_pr["E_teorica_stc_kWh"] * df_pr["C_k25"]


def resumir(df, etiqueta_col, etiqueta):
    """Calcula PR (STC y 25 °C) y métricas de error para un subconjunto."""
    e_med = df["E_med_kWh"].sum()
    e_mod = df["E_mod_kWh"].sum()
    e_stc = df["E_teorica_stc_kWh"].sum()
    e_25c = df["E_teorica_25C_kWh"].sum()

    fila = {
        etiqueta_col: etiqueta,
        "PR_Medido_STC_%": (e_med / e_stc) * 100.0 if e_stc > 0 else np.nan,
        "PR_Modelo_STC_%": (e_mod / e_stc) * 100.0 if e_stc > 0 else np.nan,
        "PR_Medido_25C_%": (e_med / e_25c) * 100.0 if e_25c > 0 else np.nan,
        "PR_Modelo_25C_%": (e_mod / e_25c) * 100.0 if e_25c > 0 else np.nan,
        # Temperatura de módulo promedio solo en horas con sol
        "Temp_Modulo_Prom_C": df.loc[df["GTI"] > 0, "T_mod"].mean(),
    }
    fila.update(calcular_metricas(df["P_med"], df["P_mod"]).to_dict())
    return fila


# =============================================================================
# 6. AGRUPACIÓN Y CÁLCULO MENSUAL DE PR
# =============================================================================
df_pr["Año_Mes"] = df_pr.index.to_period("M")

df_mensual = pd.DataFrame([
    resumir(df_mes, "Periodo", str(p))
    for p, df_mes in df_pr.groupby("Año_Mes")
])


# =============================================================================
# 7. AGRUPACIÓN Y CÁLCULO ESTACIONAL DE PR (HEMISFERIO SUR)
# =============================================================================
def obtener_estacion(mes):
    if mes in [12, 1, 2]:
        return "Verano"
    elif mes in [3, 4, 5]:
        return "Otoño"
    elif mes in [6, 7, 8]:
        return "Invierno"
    else:
        return "Primavera"


df_pr["Estacion"] = df_pr.index.month.map(obtener_estacion)
orden_estaciones = ["Verano", "Otoño", "Invierno", "Primavera"]

df_estacional = pd.DataFrame([
    resumir(df_pr[df_pr["Estacion"] == est], "Estacion", est)
    for est in orden_estaciones if not df_pr[df_pr["Estacion"] == est].empty
])

# =============================================================================
# 8. GENERACIÓN DEL ARCHIVO CSV CON RESULTADOS
# =============================================================================
ruta_csv = dir_res / metricas

with open(ruta_csv, "w", encoding="utf-8") as f:
    f.write("# RESUMEN DE PERFORMANCE RATIO MENSUAL\n")
    df_mensual.to_csv(f, index=False)
    f.write("\n# RESUMEN DE PERFORMANCE RATIO ESTACIONAL\n")
    df_estacional.to_csv(f, index=False)

print(f"\n[INFO] Archivo CSV guardado en: {ruta_csv}")

# =============================================================================
# 9. VISUALIZACIÓN GRÁFICA Y GUARDADO DE FIGURAS
# =============================================================================
# Las barras no llevan color explícito: se usa el ciclo de colores por defecto de
# matplotlib, en el orden en que se dibujan (azul, naranja, verde, rojo).
width = 0.2

# 1. Evolución mensual del PR
fig, ax = plt.subplots(figsize=(14, 6.5))
x_labels = df_mensual["Periodo"]
x = np.arange(len(x_labels))

ax.bar(
    x - 1.5 * width,
    df_mensual["PR_Medido_STC_%"],
    width,
    label="PR Medido (STC)",
)
ax.bar(
    x - 0.5 * width,
    df_mensual["PR_Medido_25C_%"],
    width,
    label="PR Medido (25°C)",
)
ax.bar(
    x + 0.5 * width,
    df_mensual["PR_Modelo_STC_%"],
    width,
    label="PR Modelo (STC)",
)
ax.bar(
    x + 1.5 * width,
    df_mensual["PR_Modelo_25C_%"],
    width,
    label="PR Modelo (25°C)",
)

ax.set_ylabel("Performance Ratio (%)")
ax.set_xticks(x)
ax.set_xticklabels(x_labels, rotation=45, ha="right")
ax.set_ylim(70, 100)
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="upper left")

fig.tight_layout()
ruta_grafico_mensual = dir_img / pr_mensual
fig.savefig(ruta_grafico_mensual, dpi=300)
plt.close(fig)
print(f"[INFO] Gráfico mensual guardado en: {ruta_grafico_mensual}")

# 2. PR estacional
fig, ax = plt.subplots(figsize=(9, 6.5))
x_labels_est = df_estacional["Estacion"]
x_est = np.arange(len(x_labels_est))

ax.bar(
    x_est - 1.5 * width,
    df_estacional["PR_Medido_STC_%"],
    width,
    label="PR Medido (STC)",
)
ax.bar(
    x_est - 0.5 * width,
    df_estacional["PR_Medido_25C_%"],
    width,
    label="PR Medido (25°C)",
)
ax.bar(
    x_est + 0.5 * width,
    df_estacional["PR_Modelo_STC_%"],
    width,
    label="PR Modelo (STC)",
)
ax.bar(
    x_est + 1.5 * width,
    df_estacional["PR_Modelo_25C_%"],
    width,
    label="PR Modelo (25°C)",
)

ax.set_ylabel("Performance Ratio (%)")
ax.set_xticks(x_est)
ax.set_xticklabels(x_labels_est)
ax.set_ylim(70, 100)
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="upper left")

fig.tight_layout()
ruta_grafico_estacional = dir_img / pr_estacional
fig.savefig(ruta_grafico_estacional, dpi=300)
plt.close(fig)
print(f"[INFO] Gráfico estacional guardado en: {ruta_grafico_estacional}")
