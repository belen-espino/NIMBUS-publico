import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import pandas as pd
import os

from config import seguidor_planta, sitio_planta
import matplotlib.pyplot as plt


def interpolar_huecos_de_uno(serie, method='time'):
    s = serie.copy()
    es_nan = s.isna()

    # Identifico cada racha (grupo) de NaN consecutivos
    grupos = (es_nan != es_nan.shift()).cumsum()
    tamano_hueco = es_nan.groupby(grupos).transform('sum')

    # Máscara: posiciones NaN que pertenecen a un hueco de tamaño 1
    mask_interpolado = es_nan & (tamano_hueco == 1)

    # Interpolo toda la serie
    s_interpolada = s.interpolate(method=method)

    # Solo "acepto" el valor interpolado donde el hueco era de 1 dato
    s.loc[mask_interpolado] = s_interpolada.loc[mask_interpolado]

    return s, mask_interpolado


# Defino rutas
carpeta_solar = rutas.DATOS_SOLARES_CRUDOS
carpeta_GHI = rutas.DATOS_PROCESADOS
CT = 'CT1'
cardinal = 'NORTE'

lcim = pd.read_csv(
    rutas.LCIM,
    index_col=0)
lcim.index = pd.to_datetime(lcim.index)
lcim = lcim.loc[lcim.index > '2023-01-01']

sitio = sitio_planta
seguidor = seguidor_planta

# --- Lectura de GHI (específico de mis datos) ---
df_ghi = pd.read_csv(f'{carpeta_GHI}/GHI_{CT}_etiqueta_al_final_v8.csv',
                     index_col=0)
df_ghi.index = pd.to_datetime(df_ghi.index)
ghi = df_ghi['GHI(W/m2)'].copy()

# --- Aplico la función ---
ghi_interpolado, mask_interpolado = interpolar_huecos_de_uno(ghi,
                                                             method='time')

lcim_serie = lcim['GHI']

fig, ax = plt.subplots(figsize=(14, 5))

# Puntos no interpolados (datos originales válidos)
ax.scatter(ghi_interpolado.index[~mask_interpolado],
           ghi_interpolado[~mask_interpolado],
           s=5,
           color='steelblue',
           label='Datos originales')

# Puntos interpolados (huecos de 1 dato)
ax.scatter(ghi_interpolado.index[mask_interpolado],
           ghi_interpolado[mask_interpolado],
           s=20,
           color='red',
           label='Interpolados (hueco=1)')

# Puntos modelados por LCIM
ax.scatter(lcim_serie.index,
           lcim_serie,
           s=5,
           color='green',
           alpha=0.5,
           label='Modelo LCIM')

ax.set_xlabel('Tiempo')
ax.set_ylabel('GHI (W/m²)')
ax.set_title('GHI vs Tiempo — interpolados en rojo, LCIM en verde')
ax.legend()
plt.tight_layout()
plt.show()
