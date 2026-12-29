import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import pandas as pd
from pvlib.soiling import kimber

ruta = rutas.PRECIPITACION_INUMET
ruta_gti = rutas.DATOS_PROCESADOS / "GTI_procesada_v6.csv"

df_gti = pd.read_csv(ruta_gti, index_col=0)
df_gti.index = pd.to_datetime(df_gti.index)

df = pd.read_csv(ruta, index_col=0, sep=';')
df.index = pd.to_datetime(df.index)
df = df.loc[df.estacion_id == 'Salto G3']
df.drop(['estacion_id'], axis=1, inplace=True)

# Correr kimber sobre la serie horaria COMPLETA, sin recortar antes
soiling = kimber(df['precip_horario'])

# soiling es pérdida acumulada -> convertir a soiling ratio (fracción de potencia disponible)
soiling_ratio = 1 - soiling

# Reindexar a la resolución 5-minutal de GTI, manteniendo el último valor conocido (ffill)
soiling_ratio_5min = soiling_ratio.reindex(df_gti.index, method='ffill')

# Rellenar hacia atrás por si el primer timestamp de GTI es anterior al primer dato de soiling
soiling_ratio_5min = soiling_ratio_5min.bfill()

# Chequeo de NaNs remanentes (gaps sin cobertura de lluvia)
n_nan = soiling_ratio_5min.isna().sum()
print(soiling_ratio_5min.min())

# Aplicar a la serie GTI (ajustá 'GTI' al nombre real de tu columna)
# df_gti['GTI_con_soiling'] = df_gti['GTI'] * soiling_ratio_5min
