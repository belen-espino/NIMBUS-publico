import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import LATITUD_ESTACION, LONGITUD_ESTACION
from config import NOMBRE_PLANTA

import os

from recurso_solar.utils.utils_general import concatenar_dfs
import pandas as pd
import matplotlib.pyplot as plt
from recurso_solar.utils.variables_solares import calcular_variables_solares
import numpy as np
# from config import sitio_planta

# Defino rutas y leo datos de GHI
out_dir = rutas.DATOS_PROCESADOS
carpeta_solar = rutas.DATOS_SOLARES_CRUDOS
archivos_todos = os.listdir(carpeta_solar)
archivos = [
    file for file in archivos_todos
    if "Informe semanal_202" in file and "$" not in file
]

# Leo archivos GTI medidos, hago limpieza y los ordeno por fecha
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

# Calculo variables solares
fechas = df.index
fechas = fechas - pd.Timedelta(minutes=2, seconds=30)
# Coordenadas de la planta
LATdeg = LATITUD_ESTACION  # estación meteo (Datos/privado.json)
LONdeg = LONGITUD_ESTACION
DOY = fechas.dayofyear
HRA = fechas.hour
MIN = fechas.minute
YEA = fechas.year
UTC = -3
CSZ, fn, DELTArad, Wrad, EcTmin, AZrad = calcular_variables_solares(
    LATdeg, LONdeg, DOY, HRA, MIN, YEA, UTC)

# Ordeno archivos GTI medidos por CT y cardinal
CT = ['CT1', 'CT2']
cardinal = ['NORTE', 'SUR']

df_gti = pd.DataFrame(index=df.index)
for ct in CT:
    for car in cardinal:
        GTI_medido = df[f'{NOMBRE_PLANTA} - Meteo {ct} - PIRANOMETRO {car} (W/m2)']
        GTI_medido.name = f'GTI_{ct}_{car}'
        df_gti[f'GTI_{ct}_{car}'] = GTI_medido

# Sustituyo valores de GTI medidos por los corregidos, pero solo durante el día (CSZ > 0)
mask_dia = CSZ > 0
cant_datos = {}
cols_gti = [f'GTI_{ct}_{car}' for ct in CT for car in cardinal]


def registrar(nombre, d=None):
    cant_datos[nombre] = (df_gti if d is None else d)[cols_gti].notna().sum()


for ct in CT:
    col_gti = f'GTI_{ct}_SUR'
    col_corr = f'{NOMBRE_PLANTA} - Meteo {ct} - Piranometro Sur Corrected (W/m2)'
    mask = mask_dia & df_gti[col_gti].isna()
    df_gti.loc[mask, col_gti] = df.loc[mask, col_corr]

registrar('original')
# Datos diurnos
df_gti[CSZ < 0] = np.nan
registrar('diurnos')

# Correcciones basicas
df_gti[CSZ < 0.174] = np.nan  #altura solar mayor a 10 para evitar sombreados
registrar('altura solar gt 10')
# df_gti[CSZ <= 0] = 0
for col in df_gti.columns:
    df_gti.loc[(CSZ > 0) & (df_gti[col] <= 0), col] = np.nan
    df_gti.loc[df_gti[col] > 2000, col] = np.nan
    df_gti.loc[(CSZ < 0.174) & (df_gti[col] > 500), col] = np.nan
    df_gti.loc[df_gti[col] < 5, col] = np.nan  # menor a 5 son raros

registrar('valores raros (diurnos lt 0, mayores a 2000, menores 5)')
df_gti.loc[df_gti['GTI_CT2_NORTE'] ==
           913] = np.nan  ## valor no válido, identificado visualmente
# Filtros manuales por inspección visual de los datos
# CT2 NORTE: un período inválido
filtro_ct2_norte = (df_gti.index >= '2024-12-13 09:25') & (
    df_gti.index <= '2024-12-16 12:30')
df_gti.loc[filtro_ct2_norte, 'GTI_CT2_NORTE'] = np.nan

# CT2 SUR: tres períodos inválidos
filtro_ct2_sur = (((df_gti.index >= '2024-12-13 09:55') &
                   (df_gti.index <= '2024-12-16 12:30')) |
                  ((df_gti.index >= '2024-10-15 13:25') &
                   (df_gti.index <= '2024-10-21 19:00')) |
                  ((df_gti.index >= '2024-04-16 11:30') &
                   (df_gti.index <= '2024-04-16 13:45')))
df_gti.loc[filtro_ct2_sur, 'GTI_CT2_SUR'] = np.nan

filtro_ct1 = ((df_gti.index >= '2024-03-20 10:50') &
              (df_gti.index <= '2024-03-20 14:35'))
df_gti.loc[filtro_ct1, 'GTI_CT1_NORTE'] = np.nan
df_gti.loc[filtro_ct1, 'GTI_CT1_SUR'] = np.nan
registrar('invalidos - inspeccion visual')
df_gti['CSZ'] = CSZ
# Guardo archivos corregidos y ordenados por fecha
print(df_gti.head())
cant_datos = pd.DataFrame(cant_datos).T
cant_datos.index.name = 'Filtro'
cant_datos.to_csv(os.path.join(out_dir, f'filtros_gti_v2.csv'))
print(cant_datos)
# df_gti.to_csv(os.path.join(out_dir, f'GTI_procesada_v6.csv'))
