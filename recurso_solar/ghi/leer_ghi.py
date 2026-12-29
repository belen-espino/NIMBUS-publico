import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import os
import pandas as pd
import plotly.express as px
import numpy as np
from recurso_solar.utils.variables_solares import *
from recurso_solar.utils.programas_Agustin.FunPy.ver_datos_graficas import *
from recurso_solar.utils.utils_general import concatenar_dfs

from config import LONdeg, LATdeg
# Defino si trabajo con estación 1 o 2
CT = 'CT2'

# Defino rutas y leo datos de GHI
carpeta_solar = rutas.DATOS_SOLARES_CRUDOS
archivos_todos = os.listdir(carpeta_solar)
archivos = [
    file for file in archivos_todos
    if "Informe semanal_202" in file and "$" not in file
]

# Leo archivos de GHI crudos
df = concatenar_dfs(carpeta_solar, archivos)
saco_cols = [
    col for col in df.columns if "TEMPERATURA" in col or "TEMPERARTURA" in col
]

df.drop(columns=saco_cols, inplace=True)
# No tengo muy claro porqué, pero a veces aparecen duplicados
df = df.drop_duplicates(subset="Fecha", keep="last")
df.set_index("Fecha", inplace=True)
df.index = pd.to_datetime(df.index)
df = df.sort_index()

df_ghi = df[[
    f'{NOMBRE_PLANTA} - Meteo CT1 - PIRANOMETRO ESTACION METEO (W/m2)',
    f'{NOMBRE_PLANTA} - Meteo CT2 - PIRANOMETRO ESTACION METEO (W/m2)'
]]
df_ghi.rename(columns={
    f'{NOMBRE_PLANTA} - Meteo CT1 - PIRANOMETRO ESTACION METEO (W/m2)':
    'GHI_CT1',
    f'{NOMBRE_PLANTA} - Meteo CT2 - PIRANOMETRO ESTACION METEO (W/m2)':
    'GHI_CT2'
},
              inplace=True)

df_mcclear = pd.read_csv(rutas.MCCLEAR,
                         skiprows=37,
                         sep=';')
print(df_mcclear.columns)
df_mcclear['Observation period'] = pd.to_datetime(
    df_mcclear['Observation period'].str.split('/').str[0])
df_mcclear.set_index('Observation period', inplace=True)
df_mcclear.index = pd.to_datetime(df_mcclear.index)
df_mcclear.index = df_mcclear.index - pd.Timedelta(hours=3)
df_mcclear = df_mcclear * 60

df_mcclear = df_mcclear.resample('5min', label='right').mean()
df_ghi['mc_clear'] = df_mcclear['Clear sky GHI']
df_ghi.to_csv(
    os.path.join(rutas.DATOS_PROCESADOS, f'comparacion_ghi_label_right.csv'))
