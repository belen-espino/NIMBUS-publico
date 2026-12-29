"""
Herramienta EXPLORATORIA (no forma parte del pipeline de calibración) para
comparar la potencia MEDIDA contra la potencia del MODELO FINAL (con el
ajuste cuadrático de site-adaptation ya aplicado, usando el parámetro c ya
calibrado), con hover interactivo que muestra la fecha de cada punto.

El objetivo es poder pasar el mouse sobre los puntos que se alejan de la
diagonal 1:1 (o que tienen un residuo grande) e identificar a qué día/hora
corresponden, para después investigarlos puntualmente.

Nota de diseño: este script DUPLICA la carga y sincronización de datos
(equivalente a las Secciones 1-3 de planta_completa_ajuste_lineal.py)
porque es un script exploratorio de uso ocasional, separado a propósito
del pipeline de calibración. La función de ajuste (aplicar_ajuste_cuadratico)
y el valor de PMAX_KW SÍ se importan directamente del script principal, para
no tener el parámetro calibrado (c) duplicado en dos lugares.

Requiere: pip install plotly
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA


import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from modelo_planta.planta_completa import planta_completa
from modelo_planta.planta_completa_ajuste_cuadratico import aplicar_ajuste_cuadratico, PMAX_KW

# =============================================================================
# 1. CONFIGURACIÓN DE RUTAS (igual que en planta_completa_ajuste_lineal.py)
# =============================================================================
ruta_ghi_ct1 = rutas.DATOS_PROCESADOS / "GHI_CT1_etiqueta_al_final_v9.csv"
ruta_ghi_ct2 = rutas.DATOS_PROCESADOS / "GHI_CT2_etiqueta_al_final_v9.csv"
ruta_temp = rutas.TEMPERATURAS
ruta_potencia = rutas.DATOS_PROCESADOS / "potencia_activa_exportada.csv"
ruta_eliminados = rutas.DATOS_PROCESADOS / "eliminados_bandas_v2.csv"

df_eliminados = pd.read_csv(ruta_eliminados, index_col=0)
idx_eliminados = pd.to_datetime(df_eliminados.index)

# =============================================================================
# 2. CARGA Y HOMOGENIZACIÓN DE SERIES TEMPORALES (igual que Sección 2)
# =============================================================================
ghi_ct1_df = pd.read_csv(ruta_ghi_ct1, index_col=0)
ghi_ct1_df.index = pd.to_datetime(ghi_ct1_df.index)
nombre_col_ghi = ghi_ct1_df.columns[0]
ghi_ct1 = ghi_ct1_df.iloc[:, 0]

ghi_ct2_df = pd.read_csv(ruta_ghi_ct2, index_col=0)
ghi_ct2_df.index = pd.to_datetime(ghi_ct2_df.index)
ghi_ct2 = ghi_ct2_df.iloc[:, 0]

idx_ghi_comun = ghi_ct1.index.intersection(ghi_ct2.index)
ghi = (ghi_ct1.loc[idx_ghi_comun] + ghi_ct2.loc[idx_ghi_comun]) / 2.0
ghi.name = nombre_col_ghi

df_temp = pd.read_csv(ruta_temp, index_col=0)
df_temp.index = pd.to_datetime(df_temp.index)

col_temp_ct1 = f"{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)"
col_temp_ct2 = f"{NOMBRE_PLANTA} - Meteo CT2 - METEO TEMPERATURA AMBIENTE (ºC)"
temp = df_temp[[col_temp_ct1, col_temp_ct2]].mean(axis=1)
temp.name = "Temp_promedio_CT1_CT2"

idx_comun = ghi.index.intersection(temp.index)
ghi = ghi.loc[idx_comun]
temp = temp.loc[idx_comun]

ghi = ghi.drop(labels=idx_eliminados, errors="ignore")
temp = temp.drop(labels=idx_eliminados, errors="ignore")

df_pot = pd.read_csv(ruta_potencia, index_col=0)
df_pot.index = pd.to_datetime(df_pot.index)
df_pot = df_pot.drop(labels=idx_eliminados, errors="ignore")
pot = df_pot[f"{NOMBRE_PLANTA} - Meter Satec PPC - POTENCIA ACTIVA EXPORTADA (kW)"]

# =============================================================================
# 3. EJECUCIÓN DEL MODELO Y SINCRONIZACIÓN (igual que Sección 3)
# =============================================================================
ghi_input = ghi.to_frame() if isinstance(ghi, pd.Series) else ghi
df_res_planta = planta_completa(ghi_input, temp.squeeze())

pac = df_res_planta["P_Neta_W"] / 1000.0  # [kW]

pot = pot.squeeze()
pac = pac.squeeze()

idx_sincro = pot.index.intersection(pac.index).difference(idx_eliminados)

df_sincro = pd.concat({
    "pot": pot.loc[idx_sincro],
    "pac": pac.loc[idx_sincro]
},
                      axis=1).dropna()

pot_filtrada = df_sincro["pot"]
pac_filtrada = df_sincro["pac"]
idx_limpio = df_sincro.index

gti = df_res_planta.loc[idx_limpio, "GTI_Wm2"]

print(f"Registros sincronizados disponibles: {len(idx_limpio)}")

# =============================================================================
# 4. APLICACIÓN DEL MODELO FINAL (ajuste cuadrático, c ya calibrado)
# =============================================================================
# Usa el valor de c por defecto definido en planta_completa_ajuste_lineal.py
# (el ya calibrado sobre todo el conjunto de datos, ver Sección 4 de ese
# script). Si volviste a calibrar y cambiaste ese default, este script toma
# el valor actualizado automáticamente porque lo importa de ahí.
pac_corregida = aplicar_ajuste_cuadratico(pac_filtrada,
                                          pmax=PMAX_KW,
                                          truncar_negativos=True)

# =============================================================================
# 5. ARMADO DEL DATAFRAME PARA GRAFICAR (con fecha y residuos para el hover)
# =============================================================================
UMBRAL_POT_PARA_ERROR_REL_KW = 10.0  # evita relativos explosivos cerca de P=0

df_plot = pd.DataFrame({
    "fecha": idx_limpio,
    "P_medida_kW": pot_filtrada.to_numpy(),
    "P_modelo_ajustado_kW": pac_corregida.to_numpy(),
    "GTI_Wm2": gti.to_numpy(),
})
df_plot["dia"] = df_plot["fecha"].dt.strftime("%Y-%m-%d")
df_plot["hora"] = df_plot["fecha"].dt.strftime("%H:%M")

df_plot["error_kW"] = df_plot["P_modelo_ajustado_kW"] - df_plot["P_medida_kW"]
df_plot["error_relativo_%"] = (
    100.0 * df_plot["error_kW"] / df_plot["P_medida_kW"].where(
        df_plot["P_medida_kW"] > UMBRAL_POT_PARA_ERROR_REL_KW))

# =============================================================================
# 6. SCATTER INTERACTIVO: P MEDIDA VS. P MODELO (AJUSTADO), CON HOVER DE FECHA
# =============================================================================
# Color por el error (kW): así los puntos que más se alejan de la diagonal
# saltan a la vista además de por su posición.
lim_max = max(df_plot["P_medida_kW"].max(),
              df_plot["P_modelo_ajustado_kW"].max())

fig1 = px.scatter(
    df_plot,
    x="P_medida_kW",
    y="P_modelo_ajustado_kW",
    color="error_kW",
    color_continuous_scale="RdBu_r",
    color_continuous_midpoint=0,
    hover_data={
        "fecha": True,
        "dia": True,
        "hora": True,
        "GTI_Wm2": ":.1f",
        "error_kW": ":.1f",
        "error_relativo_%": ":.1f",
        "P_medida_kW": ":.1f",
        "P_modelo_ajustado_kW": ":.1f",
    },
    opacity=0.6,
    title="Potencia medida vs. modelo final (ajuste cuadrático aplicado)",
    labels={
        "P_medida_kW": "P medida [kW]",
        "P_modelo_ajustado_kW": "P modelo ajustado [kW]",
        "error_kW": "Error (modelo - medida) [kW]",
    },
)

fig1.add_shape(
    type="line",
    x0=0,
    y0=0,
    x1=lim_max,
    y1=lim_max,
    line=dict(color="black", dash="dash", width=1.5),
)
fig1.update_yaxes(scaleanchor="x", scaleratio=1)
fig1.update_layout(template="plotly_white")
fig1.show()

# =============================================================================
# 7. BONUS: ERROR EN FUNCIÓN DEL TIEMPO, PARA UBICAR DÍAS PROBLEMÁTICOS
# =============================================================================
# Este gráfico suele ser más directo que el de arriba para lo que buscás
# ("días que se portan mal"): un día con un problema puntual (banda no
# filtrada, sombra, falla de un inversor, etc.) se ve como un grupo de
# puntos con error sistemáticamente alto o bajo agrupados en el eje X.
fig2 = px.scatter(
    df_plot,
    x="fecha",
    y="error_kW",
    color="GTI_Wm2",
    color_continuous_scale="Viridis",
    hover_data={
        "dia": True,
        "hora": True,
        "P_medida_kW": ":.1f",
        "P_modelo_ajustado_kW": ":.1f",
        "GTI_Wm2": ":.1f",
    },
    opacity=0.6,
    title="Error (modelo ajustado - medida) a lo largo del tiempo",
    labels={
        "error_kW": "Error (modelo - medida) [kW]",
        "fecha": "Fecha"
    },
)
fig2.add_hline(y=0, line=dict(color="black", dash="dash", width=1))
fig2.update_layout(template="plotly_white")
fig2.show()
