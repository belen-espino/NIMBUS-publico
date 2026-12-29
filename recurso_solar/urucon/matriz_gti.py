import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas


from itertools import combinations
import pandas as pd
from recurso_solar.urucon.control_calidad import a_10min_centrado
from recurso_solar.modelo_gti import modelar_gti

RUTA_MEAS = rutas.DATOS_PROCESADOS
RUTA_LCIM = rutas.LCIM
df_gti = pd.read_csv(RUTA_MEAS / 'GTI_procesada_v4.csv', index_col=0)
df_gti.index = pd.to_datetime(
    df_gti.index)  # asegurar que el index es datetime

df_gti.drop(columns=['CSZ'], inplace=True)
cols = df_gti.columns.tolist()
# ['GTI_CT1_NORTE', 'GTI_CT1_SUR', 'GTI_CT2_NORTE', 'GTI_CT2_SUR']

# Resamplear a 10 min centrado ANTES de calcular promedios
df_gti_10min = df_gti.apply(a_10min_centrado)

df_matriz = df_gti_10min.copy()

# Promedios de a 2 columnas (6 combinaciones)
for c1, c2 in combinations(cols, 2):
    nombre = f'GTI_AVG_{c1.split("_",1)[1]}_{c2.split("_",1)[1]}'
    df_matriz[nombre] = df_gti_10min[[c1, c2]].mean(axis=1)

# Promedios de a 3 columnas (4 combinaciones)
for combo in combinations(cols, 3):
    partes = [c.split("_", 1)[1] for c in combo]
    nombre = f'GTI_AVG_{"_".join(partes)}'
    df_matriz[nombre] = df_gti_10min[list(combo)].mean(axis=1)

# Promedio de las 4 columnas
df_matriz['GTI_AVG_TOTAL'] = df_gti_10min[cols].mean(axis=1)

## LCIM ##
df_lcim = pd.read_csv(RUTA_LCIM, index_col=0)
df_lcim.index = pd.to_datetime(df_lcim.index)
gti_lcim = modelar_gti(df_lcim,
                       modelo_sep='ruiz_arias',
                       col_ghi='GHI',
                       offset_seg=0)
df_matriz['GTI_LCIM'] = gti_lcim

df_matriz.to_csv(RUTA_MEAS / 'matriz_gti_10_min_v4.csv')

print(df_matriz.shape)
print(df_matriz.columns.tolist())
