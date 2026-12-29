import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import os

import pandas as pd
import plotly.express as px
import numpy as np
# from recurso_solar.utils.variables_solares import *
# from recurso_solar.utils.programas_Agustin.FunPy.ver_datos_graficas import *
from pvlib import solarposition, irradiance, atmosphere
from recurso_solar.utils.utils_general import concatenar_dfs, set_plot_style
from recurso_solar.utils.utils_solar import limite_GHI, fraccion_difusa_ruiz_arias
from recurso_solar.utils.programas_Agustin.FunPy.ver_datos_graficas import *
import matplotlib.pyplot as plt
from config import LONdeg, LATdeg, LIM_COSZ, P_ac_nominal_inv
from pvanalytics.quality import outliers

set_plot_style()
P_ac_nominal_inv = P_ac_nominal_inv / 1000

# Corrijo corrimiento datos, esto se determino visualmente
fecha_lim = '2023-12'
shift = 2

# True para guardar archivo de datos
save = False

# Defino si trabajo con estación 1 o 2
CT = 'CT1'

# Limite para filtrado
ktp_lim = 0.90

# Defino rutas y leo datos de GHI
carpeta_inv = rutas.DATOS_CRUDOS_INVERSORES
carpeta_GHI = rutas.DATOS_PROCESADOS

archivos_todos = os.listdir(carpeta_inv)
archivos = [
    file for file in archivos_todos
    if "_Inversores_20" in file and "$" not in file
]
print(archivos)
# Leo archivos de GHI crudos
df = concatenar_dfs(carpeta_inv, archivos)

# No tengo muy claro porqué, pero a veces aparecen duplicados
df = df.drop_duplicates(subset="Fecha", keep="last")
df.set_index("Fecha", inplace=True)
df.index = pd.to_datetime(df.index)
df = df.sort_index()

# Aplico corrimiento a los datos anteriores a fecha_lim
mask = df.index < fecha_lim
df.loc[mask] = df.loc[mask].shift(shift)

# Elimino GHI porque se filtra en otro script
df.drop([col for col in df.columns if "PIRANOMETRO" in col],
        axis=1,
        inplace=True)

# ── Filtrado de valores "pegados" (inversor/sensor trancado) ──────────────
MAX_REP = 3  # una tirada de MÁS de MAX_REP valores idénticos consecutivos se descarta

df_mask = df.copy()

# ── Filtrado de valores "pegados" con margen (sensor/inversor trancado) ────
MAX_REP = 3  # más de MAX_REP puntos dentro del margen se descartan → ventana de MAX_REP+1
MARGEN = 0.5  # ancho de banda tolerado (mismas unidades que los datos, acá kW)


def mascara_valores_pegados(serie, max_rep, margen):
    """True donde el punto cae en una ventana de (max_rep+1) muestras consecutivas
    cuyo rango (max - min) <= margen. Excluye los ceros; los NaN cortan la racha."""
    w = max_rep + 1
    rango = serie.rolling(w).max() - serie.rolling(
        w).min()  # NaN si la ventana toca un NaN
    ventana_trancada = rango <= margen  # marca el último punto de cada ventana
    mask = pd.Series(False, index=serie.index)
    for k in range(w):  # propago la marca a los w puntos
        mask |= ventana_trancada.shift(-k, fill_value=False)
    return mask & serie.ne(0)  # excluyo ceros (noche)


for col in df_mask.columns:
    mask = mascara_valores_pegados(df_mask[col], MAX_REP, MARGEN)
    n = int(mask.sum())
    if n:
        print(
            f"{col}: {n} puntos seteados a NaN por estar pegados (margen={MARGEN})"
        )
    df_mask.loc[mask, col] = np.nan

i = 0
for col in df_mask.columns:
    if i > 5:
        break
    plt.plot(df_mask.index, df_mask[col], label='mask', zorder=2)
    plt.plot(df.index, df[col], label='original', zorder=1)
    plt.title(col)
    plt.legend()
    plt.grid()
    plt.show()
    i += 1

# df.to_csv(os.path.join(rutas.DATOS_PROCESADOS, f'potencia_inversores.csv'))
