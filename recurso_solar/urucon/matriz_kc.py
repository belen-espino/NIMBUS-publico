import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt


from recurso_solar.modelo_gti import calcular_gti, calcular_variables_solares, calcular_seguimiento, modelar_gti
from config import sitio_planta, seguidor_planta

RUTA_MEAS = rutas.DATOS_PROCESADOS
RUTA_LCIM = rutas.LCIM
plot = False
save = True

comparacion = 'modelo_ghi'  # 'lcim' o 'modelo_ghi'

if comparacion == 'lcim':
    resample = 10
    offset = 0
    ruta_matriz_gti = RUTA_MEAS / 'matriz_gti_10_min_v4.csv'
    ruta_salida = RUTA_MEAS / 'matriz_kc_10_min_v4.csv'
elif comparacion == 'modelo_ghi':
    resample = 5
    offset = 150
    ruta_matriz_gti = RUTA_MEAS / 'matriz_gti_modelo.csv'
    ruta_salida = RUTA_MEAS / 'matriz_kc_modelo_ghi_v2.csv'
else:
    raise ValueError("comparacion debe ser 'lcim' o 'modelo_ghi'")

# Calculo gti clear sky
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

# resample
if comparacion == 'lcim':
    df_mcclear = df_mcclear.resample(f'{resample}min',
                                     closed='right',
                                     label='left').mean()
    df_mcclear.index = df_mcclear.index + pd.Timedelta('5min')
else:
    df_mcclear = df_mcclear.resample(f'{resample}min',
                                     closed='right',
                                     label='right').mean()
df_mcclear = df_mcclear.resample(f'{resample}min',
                                 closed='right',
                                 label='left').mean()
df_mcclear.index = df_mcclear.index + pd.Timedelta('5min')

print('offset', (resample / 2) * 60, 'segundos')
ghi = df_mcclear['Clear sky GHI']
dni_mcclear = df_mcclear['Clear sky BNI']
dhi_mcclear = df_mcclear['Clear sky DHI']

sep = {'dni': dni_mcclear, 'dhi': dhi_mcclear}

solar = calcular_variables_solares(ghi, sitio_planta, offset_seg=offset)
track = calcular_seguimiento(solar, seguidor_planta)
gti_cs = calcular_gti(ghi, sep, solar, track)['gti']

## Datos medidos ##
matriz_gti = pd.read_csv(ruta_matriz_gti, index_col=0)
matriz_gti.index = pd.to_datetime(matriz_gti.index)
# Calcular matriz Kc
matriz_kc = pd.DataFrame(index=matriz_gti.index)

# Kc de cada columna de matriz_gti
for col in matriz_gti.columns:
    nombre_kc = col.replace('GTI', 'KC')
    matriz_kc[nombre_kc] = matriz_gti[col] / gti_cs

# Guardo matriz
if save:
    matriz_kc.to_csv(ruta_salida)
    print(matriz_kc.shape)
    print(matriz_kc.columns.tolist())

if plot:
    x = np.linspace(gti_cs.min(), gti_cs.max(), 100)
    if comparacion == 'lcim':
        for col in matriz_gti.columns:
            plt.figure()
            plt.scatter(matriz_gti[col], gti_cs, s=3, alpha=0.4)
            plt.plot(x, x, color='red', linestyle='--', label='1:1 Line')
            plt.grid()
            plt.xlabel('GTI Medida (W/m2)')
            plt.ylabel('GTI Clear Sky (W/m2)')
            plt.legend()
            plt.title(f'GTI Clear Sky vs GTI {col}')
            plt.show()
        for ct in ['CT1', 'CT2']:
            for cardinal in ['NORTE', 'SUR']:
                plt.figure()
                plt.scatter(matriz_gti[f'GTI_{ct}_{cardinal}'],
                            matriz_gti['GTI_LCIM'],
                            s=3,
                            alpha=0.4)
                plt.plot(x, x, color='red', linestyle='--', label='1:1 Line')
                plt.grid()
                plt.xlabel('GTI Medida (W/m2)')
                plt.ylabel('GTI Modelada (W/m2)')
                plt.legend()
                plt.title(f'GTI LCIM vs GTI {ct} {cardinal}')
                plt.show()

    plt.figure()
    plt.plot(gti_cs, label='Clear Sky')
    if comparacion == 'lcim':
        plt.plot(matriz_gti['GTI_LCIM'], label='LCIM')
    else:
        plt.plot(matriz_gti['GTI_CT1'], label='CT1')
        plt.plot(matriz_gti['GTI_CT2'], label='CT2')
    plt.plot(matriz_gti['GTI_CT1_NORTE'], label='CT1 Norte')
    plt.plot(matriz_gti['GTI_CT1_SUR'], label='CT1 Sur')
    plt.plot(matriz_gti['GTI_CT2_NORTE'], label='CT2 Norte')
    plt.plot(matriz_gti['GTI_CT2_SUR'], label='CT2 Sur')
    plt.grid()
    plt.legend()
    plt.show()
