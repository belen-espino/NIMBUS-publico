import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import glob
import os
import warnings
import config
import matplotlib.pyplot as plt
import pandas as pd
from equipos.utils.utils_equipos import simular_temp_cell
import numpy as np

# from planta_completa_ajuste_lineal import aplicar_ajuste_lineal
from modelo_planta.planta_completa_escenarios import planta_completa
from modelo_planta.planta_completa_ajuste_cuadratico import aplicar_ajuste_cuadratico

# Desactivar advertencias numéricas irrelevantes de pvlib durante períodos sin irradiancia
warnings.filterwarnings("ignore", category=RuntimeWarning, module="pvlib.singlediode")

# =============================================================================
# 1. CONFIGURACIÓN DE RUTAS DE ACCESO Y CARPETAS DE SALIDA
# =============================================================================
# dir_escenarios = rutas.ESCENARIOS_SERIES / "analisis" / "nivel1_fraccion"
# dir_escenarios = rutas.ESCENARIOS_SERIES / "analisis" / "nivel1b_direccion"
dir_escenarios = rutas.ESCENARIOS_SERIES / "analisis" / "nivel2_estacionalidad"
ruta_temp = rutas.TEMPERATURAS

# dir_resultados = rutas.RESULTADOS / "escenarios" / "analisis_1"
# dir_resultados = rutas.RESULTADOS / "escenarios" / "analisis_1b"
dir_resultados = rutas.RESULTADOS / "escenarios" / "analisis_2"
os.makedirs(dir_resultados, exist_ok=True)


# ruta_csv_salida = os.path.join(dir_resultados, "resumen_metrics_analisis_1.csv")
# ruta_csv_salida = os.path.join(dir_resultados, "resumen_metrics_analisis_1b.csv")
ruta_csv_salida = os.path.join(dir_resultados, "resumen_metrics_analisis_2.csv")

# Búsqueda de todos los archivos CSV en el directorio de escenarios
patron_busqueda = os.path.join(dir_escenarios, "*.csv")
archivos_escenarios = sorted(glob.glob(patron_busqueda))

if not archivos_escenarios:
    raise FileNotFoundError(
        f"No se encontraron archivos CSV en la ruta especificada: {dir_escenarios}"
    )

# =============================================================================
# 2. CARGA DE DATOS CONSTANTES Y CONFIGURACIÓN DEL MODELO
# =============================================================================
df_temp = pd.read_csv(ruta_temp, index_col=0)
df_temp.index = pd.to_datetime(df_temp.index)
temp1 = df_temp[f"{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)"]
temp2 = df_temp[f"{NOMBRE_PLANTA} - Meteo CT2 - METEO TEMPERATURA AMBIENTE (ºC)"]

temp1.loc[temp1 == 0] = np.nan
temp2.loc[temp2 == 0] = np.nan

temp_base = np.nanmean([temp1, temp2], axis=0)

temp_base = pd.Series(
    np.nanmean([temp1, temp2], axis=0),
    index=temp1.index,
)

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

resultados_lista = []

# =============================================================================
# 3. BUCLE DE PROCESAMIENTO POR ESCENARIO
# =============================================================================
for ruta_ghi in archivos_escenarios:
    nombre_base = os.path.splitext(os.path.basename(ruta_ghi))[0]
    print(f"[INFO] Procesando escenario: {nombre_base}")

    # Carga y homogenización de series temporales
    ghi = pd.read_csv(ruta_ghi, index_col=0)
    ghi.index = pd.to_datetime(ghi.index)

    # Interpolación temporal de la temperatura ambiente a la resolución minutal de GHI
    idx_ghi = ghi.index

    # Unimos ambos índices para poder interpolar "hacia adentro" en los huecos de 1 min
    idx_union = temp_base.index.union(idx_ghi)
    temp_interp = temp_base.reindex(idx_union).interpolate(
        method="time",  # interpola según la distancia temporal real entre timestamps
        limit=4,  # como máximo 4 minutos consecutivos interpolados (el hueco típico entre 2 lecturas de 5 min)
        limit_area="inside",  # nunca extrapola hacia afuera del rango con datos reales
    )

    # Nos quedamos solo con los instantes que necesita GHI (resolución nativa, sin filtrar)
    ghi_loc = ghi
    temp_loc = temp_interp.reindex(idx_ghi)

    # Ejecución del modelo de planta
    df_res_planta = planta_completa(ghi_loc, temp_loc)

    # Conversión de potencias y pérdidas a kW
    pac = df_res_planta["P_Neta_W"] / 1000.0
    pac = aplicar_ajuste_cuadratico(pac)
    gti_promedio = df_res_planta["GTI_Wm2"]

    p_loss_bt_dc = df_res_planta["P_Loss_BT_DC_W"] / 1000.0
    p_loss_bt_ac = df_res_planta["P_Loss_BT_AC_W"] / 1000.0
    p_loss_inv = df_res_planta["P_Loss_Inversor_W"] / 1000.0
    p_loss_trafo = df_res_planta["P_Loss_Trafo_W"] / 1000.0
    p_loss_mt = df_res_planta["P_Loss_MT_W"] / 1000.0
    p_loss_total = df_res_planta["P_Loss_Total_W"] / 1000.0

    idx = pac.index
    gti_promedio = gti_promedio.loc[idx]

    # Cálculo de temperatura de módulo
    if isinstance(ghi_loc, pd.DataFrame):
        gti_df = ghi_loc
    else:
        gti_df = pd.DataFrame()

    t_cell_df = pd.DataFrame(index=idx)

    for inv in inversores_seleccionados:
        if not gti_df.empty and inv in gti_df.columns:
            gti_inv = gti_df[inv]
        else:
            gti_inv = gti_promedio

        t_cell_df[inv] = simular_temp_cell(gti_inv, temp_loc, tipo_modulo="555")

    t_mod_k = t_cell_df.mean(axis=1)

    # Factor de corrección de temperatura de módulo instantáneo
    c_k25 = 1.0 + GAMMA * (t_mod_k - 25.0)

    # Construcción del DataFrame de evaluación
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

    # Sin filtrado por umbral de irradiancia (IEC 61724): se utiliza df_eval completo
    df_pr = df_eval

    # Integración energética [kWh]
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

    # Porcentaje de pérdida respecto a la energía STC corregida
    pct_loss_bt_dc = (e_loss_bt_dc / e_teorica_corregida_kwh) * 100.0
    pct_loss_bt_ac = (e_loss_bt_ac / e_teorica_corregida_kwh) * 100.0
    pct_loss_inv = (e_loss_inv / e_teorica_corregida_kwh) * 100.0
    pct_loss_trafo = (e_loss_trafo / e_teorica_corregida_kwh) * 100.0
    pct_loss_mt = (e_loss_mt / e_teorica_corregida_kwh) * 100.0
    pct_loss_total = (e_loss_total / e_teorica_corregida_kwh) * 100.0

    resumen_metrics = {
        "Escenario": nombre_base,
        "Registros_Analizados_1min": len(df_pr),
        "Irradiacion_Equivalente_kWh_m2": round(irradiacion_kwh_m2, 3),
        "Energia_Simulada_kWh": round(e_modelo_kwh, 2),
        "Energia_Teorica_STC_kWh": round(e_teorica_stc_kwh, 2),
        "Energia_Teorica_Corregida_kWh": round(e_teorica_corregida_kwh, 2),
        "Temp_Modulo_Promedio_C": round(df_pr["T_mod"].mean(), 2),
        "PR_Estandar_Pct": round(pr_estandar, 2),
        "PR_25C_Corregido_Pct": round(pr_25c, 2),
        "Pct_Loss_BT_DC": round(pct_loss_bt_dc, 3),
        "Pct_Loss_BT_AC": round(pct_loss_bt_ac, 3),
        "Pct_Loss_INV": round(pct_loss_inv, 3),
        "Pct_Loss_Trafo": round(pct_loss_trafo, 3),
        "Pct_Loss_MT": round(pct_loss_mt, 3),
        "Pct_Loss_Total": round(pct_loss_total, 3),
    }

    resultados_lista.append(resumen_metrics)

# =============================================================================
# 4. CONSOLIDACIÓN Y EXPORTACIÓN DE RESULTADOS
# =============================================================================
if resultados_lista:
    df_resumen_global = pd.DataFrame(resultados_lista)
    df_resumen_global.to_csv(ruta_csv_salida, index=False)
    print(f"\n[ÉXITO] Matriz de métricas consolidada guardada en: {ruta_csv_salida}")
else:
    print("[ADVERTENCIA] No se generaron resultados para los escenarios analizados.")
