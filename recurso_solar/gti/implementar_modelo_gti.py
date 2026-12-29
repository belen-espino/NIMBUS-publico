import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas


from itertools import combinations
import pandas as pd
from recurso_solar.urucon.control_calidad import a_10min_centrado
from recurso_solar.modelo_gti import modelar_gti
import os
import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px

RUTA_MEAS = rutas.DATOS_PROCESADOS
RUTA_LCIM = rutas.LCIM

carpeta_solar = rutas.DATOS_SOLARES_CRUDOS
carpeta_GHI = rutas.DATOS_PROCESADOS
CTs = ['CT1', 'CT2']
cardinal = ['NORTE', 'SUR']
plot = True
# GTI con medo gti
df_gti = pd.DataFrame()

for CT in CTs:
    df = pd.read_csv(f'{carpeta_GHI}/GHI_{CT}_etiqueta_al_final_v9.csv',
                     index_col=0)
    df.index = pd.to_datetime(df.index)
    df = df.loc[df['GHI(W/m2)'] > 5]  # filtro valores de GHI menores a 5 W/m2
    gti = modelar_gti(df)
    df_gti['GTI_' + CT] = gti

df_matriz = df_gti.copy()
df_matriz['AVG_MODELO'] = df_gti[['GTI_CT1', 'GTI_CT2']].mean(axis=1)

# Medidas en tierra de gti
df_gti_meas = pd.read_csv(RUTA_MEAS / 'GTI_procesada_v6.csv', index_col=0)
df_gti_meas.index = pd.to_datetime(
    df_gti_meas.index)  # asegurar que el index es datetime
df_gti_meas.loc[
    df_gti_meas['CSZ'] <
    0.174] = np.nan  # filtro valores de CSZ menores a 10 grados (cos_z < 0.174)
df_gti_meas.drop(columns=['CSZ'], inplace=True)
cols = df_gti_meas.columns.tolist()
# ['GTI_CT1_NORTE', 'GTI_CT1_SUR', 'GTI_CT2_NORTE', 'GTI_CT2_SUR']

df_matriz[cols] = df_gti_meas[cols]

# Promedios de a 2 columnas (6 combinaciones)
for c1, c2 in combinations(cols, 2):
    nombre = f'GTI_AVG_{c1.split("_",1)[1]}_{c2.split("_",1)[1]}'
    df_matriz[nombre] = df_gti_meas[[c1, c2]].mean(axis=1)

# Promedios de a 3 columnas (4 combinaciones)
for combo in combinations(cols, 3):
    partes = [c.split("_", 1)[1] for c in combo]
    nombre = f'GTI_AVG_{"_".join(partes)}'
    df_matriz[nombre] = df_gti_meas[list(combo)].mean(axis=1)

# Promedio de las 4 columnas
df_matriz['GTI_AVG_TOTAL'] = df_gti_meas[cols].mean(axis=1)

df_matriz.to_csv(RUTA_MEAS / 'matriz_gti_modelo_v2.csv')
print('Matriz gti modelo guardada en:', RUTA_MEAS / 'matriz_gti_modelo_v2.csv')

print(df_matriz.shape)
print(df_matriz.columns.tolist())

# --- Estilo IEEE (una sola vez, arriba del script) ---
plt.rcParams.update({
    'font.family': 'Liberation Serif',
    'mathtext.fontset': 'stix',
    'axes.labelsize': 8,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'legend.fontsize': 7,
    'figure.dpi': 300,
})

if plot:
    from matplotlib.colors import LogNorm
    for col in cols:
        for ycol in ['GTI_CT1', 'GTI_CT2']:
            print(f'Comparando {col} con {ycol}')
            lo = min(df_matriz[col].min(), df_matriz[ycol].min())
            hi = max(df_matriz[col].max(), df_matriz[ycol].max())
            diag = np.linspace(lo, hi, 100)

            fig, ax = plt.subplots(figsize=(3.5, 3.5), constrained_layout=True)

            hb = ax.hexbin(
                df_matriz[col],
                df_matriz[ycol],
                gridsize=50,
                cmap='magma_r',
                norm=LogNorm(),
                mincnt=1,
                extent=(lo, hi, lo, hi),
            )
            ax.plot(diag, diag, 'k--', linewidth=0.8, label='1:1 Line')

            ax.set_aspect('equal')
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_xlabel('Measured Global Tilted Irradiance (W/m²)')
            ax.set_ylabel('Modeled Global Tilted Irradiance (W/m²)')
            ax.legend(frameon=False, loc='upper left')

            cb = fig.colorbar(hb, ax=ax)
            cb.set_label('Counts', fontsize=7)
            cb.ax.tick_params(labelsize=6)

            # fig.savefig(f'urucon/imagenes/{col}_{ycol}.pdf')
            plt.show()
