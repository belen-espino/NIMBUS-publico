import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import matplotlib.pyplot as plt
import pandas as pd
from modelo_planta.planta_completa import planta_completa
from recurso_solar.utils.utils_general import calcular_metricas
from modelo_planta.planta_completa_ajuste_cuadratico import aplicar_ajuste_cuadratico
import numpy as np

ajuste = False
# =============================================================================
# 1. CONFIGURACIÓN DE RUTAS DE ACCESO Y CARGA DE REGISTROS A EXCLUIR
# =============================================================================
import numpy as np
import pandas as pd

ruta_ghi = rutas.DATOS_PROCESADOS / "GHI_filtrada_completada_promedio.csv"
ruta_temp = rutas.TEMPERATURAS
ruta_potencia = rutas.DATOS_PROCESADOS / "potencia_activa_exportada.csv"
ruta_eliminados = rutas.DATOS_PROCESADOS / "eliminados_bandas_v3.csv"

# Carga del registro de marcas de tiempo a descartar
df_eliminados = pd.read_csv(ruta_eliminados, index_col=0)
idx_eliminados = pd.to_datetime(df_eliminados.index)

# =============================================================================
# 2. CARGA Y HOMOGENIZACIÓN DE SERIES TEMPORALES
# =============================================================================
# Se asegura que 'ghi' sea una Series (1D)
ghi_df = pd.read_csv(ruta_ghi, index_col=0)
ghi_df.index = pd.to_datetime(ghi_df.index)
ghi = ghi_df.iloc[:, 0]  # Extrae la primera columna como pd.Series
ghi.name = "GHI(W/m2)"

df_temp = pd.read_csv(ruta_temp, index_col=0)
df_temp.index = pd.to_datetime(df_temp.index)

col_ct1 = f"{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)"
col_ct2 = f"{NOMBRE_PLANTA} - Meteo CT2 - METEO TEMPERATURA AMBIENTE (ºC)"

# Reemplazo de ceros anómalos por NaN
df_temp[col_ct1] = df_temp[col_ct1].replace(0, np.nan)
df_temp[col_ct2] = df_temp[col_ct2].replace(0, np.nan)

# Promedio nativo en Pandas (mantiene índices y omite NaNs sin advertencias de NumPy)
temp = df_temp[[col_ct1, col_ct2]].mean(axis=1)

# Resampleo a 10 min sobre la serie continua
temp = temp.resample("10min", label="right", closed="right").mean()

# Homogenización de series temporales por intersección de índices
idx_comun = ghi.index.intersection(temp.index)
ghi = ghi.loc[idx_comun]
temp = temp.loc[idx_comun]

# --- Filtro: descartar instantes con GHI > 0 y temperatura faltante ---
# Al ser ambos objetos pd.Series, la comparación es unidimensional (vectorizada)
mask_excluir = (ghi > 0) & temp.isna()
idx_temp_faltante = ghi.index[mask_excluir]

n_excluidos = len(idx_temp_faltante)
print(
    f"[!] Excluyendo {n_excluidos} de {len(ghi)} registros con GHI > 0 "
    f"y temperatura faltante ({100 * n_excluidos / len(ghi):.2f} %)"
)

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
# 3. EJECUCIÓN DEL MODELO Y SINCRONIZACIÓN
# =============================================================================
# Asegurar que 'ghi_input' sea un DataFrame con la columna exacta que requiere el modelo
if isinstance(ghi, pd.Series):
    ghi_input = ghi.to_frame(name="GHI(W/m2)")
else:
    ghi_input = ghi.copy()
    ghi_input.columns = ["GHI(W/m2)"]

# 1. Ejecución de la función modificada (retorna únicamente el DataFrame)
df_res_planta = planta_completa(ghi_input, temp.squeeze())

# 2. Extracción y conversión de la potencia neta simulada de W a kW
pac = df_res_planta["P_Neta_W"] / 1000.0  # [kW]
if ajuste:
    pac = aplicar_ajuste_cuadratico(pac)
    ruta_scatter = rutas.carpeta(rutas.IMAGENES / "modelo_planta") / "scatter_con_ajuste.png"
else:
    ruta_scatter = rutas.carpeta(rutas.IMAGENES / "modelo_planta") / "scatter_sin_ajuste.png"

# 3. Asegurar dimensión 1D
pot = pot.squeeze()
pac = pac.squeeze()

# 4. Intersección de índices excluyendo etiquetas anómalas
idx_sincro = pot.index.intersection(pac.index)

# 5. Alineación estricta y eliminación de registros incompletos
df_sincro = pd.concat(
    {"pot": pot.loc[idx_sincro], "pac": pac.loc[idx_sincro]}, axis=1
).dropna()

pot_filtrada = df_sincro["pot"]
pac_filtrada = df_sincro["pac"]


idx_limpio = df_sincro.index

# Re-alineación del perfil de irradiancia GTI
gti = df_res_planta.loc[idx_limpio, "GTI_Wm2"]

# Cálculo de métricas estadísticas de validación
metricas_planta = calcular_metricas(pot_filtrada, pac_filtrada)

print("\n=======================================================")
print("MÉTRICAS PLANTA: DATOS MEDIDOS VS MODELO")
print("=======================================================")
for k, v in metricas_planta.items():
    print(f"{k}: {v:.6f}")

# =============================================================================
# 4. CÁLCULO EXTERNO DE PÉRDIDAS ENERGÉTICAS ACUMULADAS (BASE STC)
# =============================================================================
DT_HORAS = 10.0 / 60.0  # Paso de integración (5 min) [h]
P_STC = 13346.28  # Potencia pico total instalada en STC [kW]
G_STC = 1000.0  # Irradiancia STC de referencia [W/m²]

# Extracción de pérdidas brutas en vatios (W) para los instantes válidos
df_loss = df_res_planta.loc[idx_limpio]

# 1. Energía Teórica Disponible en STC (Base de referencia 100%)
e_stc_disp_kwh = (((df_loss["GTI_Wm2"] / G_STC) * P_STC) * DT_HORAS).sum()

# 2. Integración de pérdidas energéticas por subsistema [kWh]
e_loss_bt_dc_kwh = (df_loss["P_Loss_BT_DC_W"] / 1000.0 * DT_HORAS).sum()
e_loss_bt_ac_kwh = (df_loss["P_Loss_BT_AC_W"] / 1000.0 * DT_HORAS).sum()
e_loss_inv_kwh = (df_loss["P_Loss_Inversor_W"] / 1000.0 * DT_HORAS).sum()
e_loss_trafo_kwh = (df_loss["P_Loss_Trafo_W"] / 1000.0 * DT_HORAS).sum()
e_loss_mt_kwh = (df_loss["P_Loss_MT_W"] / 1000.0 * DT_HORAS).sum()

print("\n=======================================================")
print("DESGLOSE ENERGÉTICO DE PÉRDIDAS ACUMULADAS (%)")
print("=======================================================")
print("--- Normalizado según IEC 61724 (Base Energía DC STC) ---")
if e_stc_disp_kwh > 0:
    print(f"Perdida_BT_DC:     {(e_loss_bt_dc_kwh / e_stc_disp_kwh) * 100:.3f} %")
    print(f"Perdida_BT_AC:     {(e_loss_bt_ac_kwh / e_stc_disp_kwh) * 100:.3f} %")
    print(f"Perdida_Inversor:  {(e_loss_inv_kwh / e_stc_disp_kwh) * 100:.3f} %")
    print(f"Perdida_Trafo:     {(e_loss_trafo_kwh / e_stc_disp_kwh) * 100:.3f} %")
    print(f"Perdida_MT:        {(e_loss_mt_kwh / e_stc_disp_kwh) * 100:.3f} %")

# =============================================================================
# 5. VISUALIZACIÓN GRÁFICA
# =============================================================================
plt.figure(figsize=(7, 6))

x_data = pot_filtrada.to_numpy()
y_data = pac_filtrada.to_numpy()

plt.scatter(x_data, y_data, s=4, color="darkblue", alpha=0.4)

val_min = min(x_data.min(), y_data.min())
val_max = max(x_data.max(), y_data.max())

plt.plot(
    [val_min, val_max],
    [val_min, val_max],
    "r--",
    alpha=0.75,
    linewidth=1.5,
    label="Línea 1:1",
)

plt.xlabel("P medida [kW]")
plt.ylabel("P modelo [kW]")
# plt.title("Diagrama de Dispersión: Potencia Medida vs. Modelo")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="upper left")
plt.tight_layout()
plt.savefig(ruta_scatter)
plt.show()
from recurso_solar.utils.utils_general import plot_scatter_histograma

plt.rcParams.update(
    {
        "font.size": 13,
        "axes.labelsize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 13,
    }
)

plot_scatter_histograma(
    x_data, y_data, "P medida (kW)", "P modelo (kW)", (8, 6), "NIMBUS"
)


# =============================================================================
# 6. CÁLCULO DEL PERFORMANCE RATIO (PR)
# =============================================================================
TIPO_VENTANA = "ano"
PERIODO_EVALUAR = "2024"

df_pr = pd.DataFrame(
    {"P_med": pot_filtrada, "P_mod": pac_filtrada, "GTI": gti}, index=idx_limpio
)
# Filtrado por umbral de irradiancia (IEC 61724)
# df_pr = df_pr[df_pr["GTI"] >= 100.0]

if TIPO_VENTANA == "dia":
    df_ventana = df_pr.loc[df_pr.index.strftime("%Y-%m-%d") == PERIODO_EVALUAR]
elif TIPO_VENTANA == "mes":
    df_ventana = df_pr.loc[df_pr.index.strftime("%Y-%m") == PERIODO_EVALUAR]
elif TIPO_VENTANA == "ano":
    df_ventana = df_pr.loc[df_pr.index.strftime("%Y") == PERIODO_EVALUAR]
else:
    raise ValueError("Tipo de ventana no válido. Use 'dia', 'mes' o 'ano'.")

if df_ventana.empty:
    print(
        f"\n[ADVERTENCIA] No hay registros válidos para el periodo {PERIODO_EVALUAR}."
    )
else:
    e_medida_kwh = (df_ventana["P_med"] * DT_HORAS).sum()
    e_modelo_kwh = (df_ventana["P_mod"] * DT_HORAS).sum()
    irradiacion_kwh_m2 = ((df_ventana["GTI"] / G_STC) * DT_HORAS).sum()
    e_teorica_kwh = irradiacion_kwh_m2 * P_STC

    pr_medido = (e_medida_kwh / e_teorica_kwh) * 100.0
    pr_modelo = (e_modelo_kwh / e_teorica_kwh) * 100.0
    error_pr_rel = ((pr_modelo - pr_medido) / pr_medido) * 100.0

    print("\n=======================================================")
    print(f"ANÁLISIS DE PERFORMANCE RATIO (PR) - VENTANA: {PERIODO_EVALUAR}")
    print("=======================================================")
    print(f"Registros analizados (5 min, GTI >= 100 W/m²): {len(df_ventana)}")
    print(f"Irradiación equivalente (H_i):  {irradiacion_kwh_m2:.3f} kWh/m²")
    print(f"Energía Medida Generada:        {e_medida_kwh:.2f} kWh")
    print(f"Energía Modelo Generada:        {e_modelo_kwh:.2f} kWh")
    print(f"Energía Teórica Esperada (STC): {e_teorica_kwh:.2f} kWh")
    print(f"PR Medido (Planta real):        {pr_medido:.2f} %")
    print(f"PR Modelado (Simulación):       {pr_modelo:.2f} %")
    print(f"Error relativo de PR:           {error_pr_rel:.2f} %")
