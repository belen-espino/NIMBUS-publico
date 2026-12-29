import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import os
import warnings
import config
import matplotlib.pyplot as plt
import pandas as pd
from equipos.utils.utils_equipos import simular_temp_cell
from modelo_planta.planta_completa_escenarios import planta_completa
from modelo_planta.planta_completa_ajuste_cuadratico import aplicar_ajuste_cuadratico

# Desactivar advertencias numéricas irrelevantes de pvlib durante períodos sin irradiancia
warnings.filterwarnings("ignore", category=RuntimeWarning, module="pvlib.singlediode")

# =============================================================================
# 1. CONFIGURACIÓN DE RUTAS DE ACCESO Y CARPETAS DE SALIDA
# =============================================================================
ruta_ghi = rutas.ESCENARIOS_SERIES / "escenario_4_2024-12-21.csv"
ruta_temp = rutas.TEMPERATURAS

dir_resultados = rutas.carpeta(rutas.RESULTADOS / "escenarios" / "simulaciones")
dir_imagenes = rutas.carpeta(rutas.IMAGENES / "escenarios" / "simulaciones")

nombre_base = os.path.splitext(os.path.basename(ruta_ghi))[0]
ruta_csv_salida = os.path.join(dir_resultados, f"resumen_metrics_{nombre_base}.csv")
ruta_grafico_salida = os.path.join(dir_imagenes, f"grafico_{nombre_base}.png")

# =============================================================================
# 2. CARGA Y HOMOGENIZACIÓN DE SERIES TEMPORALES
# =============================================================================
ghi = pd.read_csv(ruta_ghi, index_col=0)
ghi.index = pd.to_datetime(ghi.index)

df_temp = pd.read_csv(ruta_temp, index_col=0)
df_temp.index = pd.to_datetime(df_temp.index)
temp = df_temp[f"{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)"]

idx_comun = ghi.index.intersection(temp.index)
ghi = ghi.loc[idx_comun]
temp = temp.loc[idx_comun]

# =============================================================================
# 3. EJECUCIÓN DEL MODELO DE PLANTA Y PROCESAMIENTO VECTORIAL
# =============================================================================
# `planta_completa` retorna únicamente el DataFrame de potencias/pérdidas en vatios (W)
df_res_planta = planta_completa(ghi, temp)

# Conversión de potencias y pérdidas a kW
pac = df_res_planta["P_Neta_W"] / 1000.0
pac = aplicar_ajuste_cuadratico(pac)
gti_promedio = df_res_planta["GTI_Wm2"]

# Extracción de pérdidas por subsistema en kW
p_loss_bt_dc = df_res_planta["P_Loss_BT_DC_W"] / 1000.0
p_loss_bt_ac = df_res_planta["P_Loss_BT_AC_W"] / 1000.0
p_loss_inv = df_res_planta["P_Loss_Inversor_W"] / 1000.0
p_loss_trafo = df_res_planta["P_Loss_Trafo_W"] / 1000.0
p_loss_mt = df_res_planta["P_Loss_MT_W"] / 1000.0
p_loss_total = df_res_planta["P_Loss_Total_W"] / 1000.0

if isinstance(ghi, pd.DataFrame):
    cols_datos = [
        c
        for c in ghi.columns
        if c.lower() not in ["fecha", "datetime", "time", "timestamp", "date"]
    ]
    if len(cols_datos) == 1:
        ghi_grafico = ghi[cols_datos[0]]
    else:
        ghi_grafico = ghi[cols_datos].mean(axis=1)
else:
    ghi_grafico = ghi

idx = pac.index
ghi_grafico = ghi_grafico.loc[idx]
gti_promedio = gti_promedio.loc[idx]

# =============================================================================
# 4. VISUALIZACIÓN GRÁFICA Y GUARDADO DE FIGURA
# =============================================================================
fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, sharex=True, figsize=(10, 8))

ax1.plot(
    idx,
    pac / 1000.0,
    label="Potencia Neta Simulada (MW)",
    color="tab:orange",
)
ax1.plot(
    idx,
    p_loss_total / 1000.0,
    label="Pérdidas Totales (MW)",
    color="tab:pink",
    linestyle="--",
)
ax1.set_ylabel("Potencia (MW)")
ax1.grid(True)
ax1.legend(loc="upper right")
ax1.set_title(f"Resultados de Simulación de Planta - Escenario: {nombre_base}")

ax2.plot(idx, ghi_grafico, label="GHI Promedio Espacial", color="tab:green")
ax2.plot(idx, gti_promedio, label="GTI Promedio Espacial", color="tab:blue")
ax2.set_xlabel("Fecha / Hora")
ax2.set_ylabel("Irradiancia ($W/m^2$)")
ax2.grid(True)
ax2.legend(loc="upper right")

plt.tight_layout()
plt.savefig(ruta_grafico_salida, dpi=300)
print(f"[INFO] Gráfico de la simulación guardado en: {ruta_grafico_salida}")
plt.show()

# =============================================================================
# 5. CÁLCULO DE TEMPERATURA DE MÓDULO, ENERGÍAS Y PR NORMATIVO
# =============================================================================
P_STC = 13346.28  # Potencia nominal de la planta [kW]
G_STC = 1000.0  # Irradiancia de referencia STC [W/m²]
DT_HORAS = 1.0 / 60.0  # Paso de integración temporal (1 minuto) [h]
GAMMA = config.specs_555["gamma_pmp"] / 100.0  # Coeficiente de temperatura [1/°C]

inversores_seleccionados = [
    "1-14",
    "1-24",
    "2-20",
    "1-06",
    "2-01",
    "2-11",
]

if isinstance(ghi, pd.DataFrame):
    gti_df = ghi
else:
    gti_df = pd.DataFrame()

t_cell_df = pd.DataFrame(index=idx)

for inv in inversores_seleccionados:
    if not gti_df.empty and inv in gti_df.columns:
        gti_inv = gti_df[inv]
    else:
        gti_inv = gti_promedio

    t_cell_df[inv] = simular_temp_cell(gti_inv, temp, tipo_modulo="555")

t_mod_k = t_cell_df.mean(axis=1)

# Factor de corrección de temperatura de módulo instantáneo
c_k25 = 1.0 + GAMMA * (t_mod_k - 25.0)

# Construcción de DataFrame para evaluación de indicadores bajo norma
df_eval = pd.DataFrame(
    {
        "P_neta_kW": pac,
        "GTI": gti_promedio,
        "C_k25": c_k25,
        "T_mod": t_mod_k,
        "P_Loss_BT_DC_kW": p_loss_bt_dc,
        "P_Loss_BT_AC_kW": p_loss_bt_ac,
        "P_Loss_INV_kW": p_loss_inv,
        "P_Loss_Trafo_kW": p_loss_trafo,
        "P_Loss_MT_kW": p_loss_mt,
        "P_Loss_Total_kW": p_loss_total,
    },
    index=idx,
)

# Filtrado por umbral de irradiancia (IEC 61724)
df_pr = df_eval[df_eval["GTI"] >= 100.0]

if not df_pr.empty:
    # Integración energética en kWh
    e_modelo_kwh = (df_pr["P_neta_kW"] * DT_HORAS).sum()
    e_teorica_corregida_kwh = (
        (df_pr["C_k25"] * P_STC * df_pr["GTI"] * DT_HORAS) / G_STC
    ).sum()

    irradiacion_kwh_m2 = ((df_pr["GTI"] / G_STC) * DT_HORAS).sum()
    e_teorica_stc_kwh = irradiacion_kwh_m2 * P_STC

    pr_estandar = (e_modelo_kwh / e_teorica_stc_kwh) * 100.0
    pr_25c = (e_modelo_kwh / e_teorica_corregida_kwh) * 100.0

    # Integración de energías de pérdidas [kWh]
    e_loss_bt_dc = (df_pr["P_Loss_BT_DC_kW"] * DT_HORAS).sum()
    e_loss_bt_ac = (df_pr["P_Loss_BT_AC_kW"] * DT_HORAS).sum()
    e_loss_inv = (df_pr["P_Loss_INV_kW"] * DT_HORAS).sum()
    e_loss_trafo = (df_pr["P_Loss_Trafo_kW"] * DT_HORAS).sum()
    e_loss_mt = (df_pr["P_Loss_MT_kW"] * DT_HORAS).sum()
    e_loss_total = (df_pr["P_Loss_Total_kW"] * DT_HORAS).sum()

    # Cálculo del porcentaje de pérdida respecto a la energía STC corregida por temperatura
    pct_loss_bt_dc = (e_loss_bt_dc / e_teorica_corregida_kwh) * 100.0
    pct_loss_bt_ac = (e_loss_bt_ac / e_teorica_corregida_kwh) * 100.0
    pct_loss_inv = (e_loss_inv / e_teorica_corregida_kwh) * 100.0
    pct_loss_trafo = (e_loss_trafo / e_teorica_corregida_kwh) * 100.0
    pct_loss_mt = (e_loss_mt / e_teorica_corregida_kwh) * 100.0
    pct_loss_total = (e_loss_total / e_teorica_corregida_kwh) * 100.0

    resumen_pct = {
        "Pérdida_BT_DC": pct_loss_bt_dc,
        "Pérdida_BT_AC": pct_loss_bt_ac,
        "Pérdida_Inversor": pct_loss_inv,
        "Pérdida_Transformador": pct_loss_trafo,
        "Pérdida_Media_Tensión": pct_loss_mt,
        "Pérdida_Total": pct_loss_total,
    }

    print("\n=======================================================")
    print("DESGLOSE ENERGÉTICO DE PÉRDIDAS ACUMULADAS (%)")
    print("Respecto a la Energía Teórica Corregida por Temp (STC_25°C)")
    print("=======================================================")
    for k, v in resumen_pct.items():
        print(f"{k}: {v:.4f} %")

    # Guardado de métricas en CSV
    resumen_metrics = {
        "Escenario": [nombre_base],
        "Registros_Analizados_1min": [len(df_pr)],
        "Irradiacion_Equivalente_kWh_m2": [round(irradiacion_kwh_m2, 3)],
        "Energia_Simulada_kWh": [round(e_modelo_kwh, 2)],
        "Energia_Teorica_STC_kWh": [round(e_teorica_stc_kwh, 2)],
        "Energia_Teorica_Corregida_kWh": [round(e_teorica_corregida_kwh, 2)],
        "Temp_Modulo_Promedio_C": [round(df_pr["T_mod"].mean(), 2)],
        "PR_Estandar_Pct": [round(pr_estandar, 2)],
        "PR_25C_Corregido_Pct": [round(pr_25c, 2)],
        "Pct_Loss_BT_DC": [round(pct_loss_bt_dc, 3)],
        "Pct_Loss_BT_AC": [round(pct_loss_bt_ac, 3)],
        "Pct_Loss_INV": [round(pct_loss_inv, 3)],
        "Pct_Loss_Trafo": [round(pct_loss_trafo, 3)],
        "Pct_Loss_MT": [round(pct_loss_mt, 3)],
        "Pct_Loss_Total": [round(pct_loss_total, 3)],
    }
    df_resumen = pd.DataFrame(resumen_metrics)
    df_resumen.to_csv(ruta_csv_salida, index=False)
    print(f"[INFO] Resumen de métricas guardado en: {ruta_csv_salida}")

    print("\n=======================================================")
    print("RESUMEN DE SIMULACIÓN Y PR CORREGIDO POR TEMPERATURA")
    print("=======================================================")
    print(f"Puntos temporales analizados (GTI >= 100 W/m²): {len(df_pr)}")
    print(
        f"Irradiación equivalente (H_i):                 {irradiacion_kwh_m2:.3f} kWh/m²"
    )
    print(
        f"Temperatura Promedio de Módulo:                {df_pr['T_mod'].mean():.2f} °C"
    )
    print(f"Energía Simulada Generada:                     {e_modelo_kwh:.2f} kWh")
    print(f"Energía Teórica Esperada (STC):                {e_teorica_stc_kwh:.2f} kWh")
    print(
        f"Energía Teórica Corregida por Temp (25°C):     {e_teorica_corregida_kwh:.2f} kWh"
    )
    print(f"Performance Ratio Estándar (PR):               {pr_estandar:.2f} %")
    print(f"Performance Ratio Corregido por Temp (PR'_25C): {pr_25c:.2f} %")
else:
    print(
        "\n[ADVERTENCIA] No hay registros con GTI >= 100 W/m² en el escenario evaluado."
    )
