import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import pandas as pd
from recurso_solar.utils.programas_Agustin.FunPy.ver_datos_graficas import *
import os
import matplotlib.pyplot as plt

from config import LATdeg, LONdeg, ancho_panel, separacion, UTC, desnivel, distancia_NS, slope_azimuth, axis_azimuth
from recurso_solar.utils.variables_solares import *

fecha_lim = pd.Timestamp('2023-12-01')
fecha_com_2024 = pd.Timestamp('2024-05-15')
fecha_fin_2024 = pd.Timestamp('2024-12-01')
estacion = 'todas'  # 'verano' o 'invierno' o 'todas'

meses_verano = [12, 1, 2]
meses_invierno = [6, 7, 8]
# Defino rutas y leo datos de GHI
carpeta_solar = rutas.DATOS_SOLARES_CRUDOS

carpeta_GHI = rutas.DATOS_PROCESADOS
CT = 'CT1'
cardinal = 'NORTE'

GHI = pd.read_csv(f'{carpeta_GHI}/GHI_{CT}_etiqueta_al_final.csv', index_col=0)

#############################################
# Calculo fecha y variables solares necesarias para modelar GTI
GHI.index = pd.to_datetime(GHI.index)
if estacion == 'verano':
    GHI = GHI[GHI.index.month.isin(meses_verano)]
elif estacion == 'invierno':
    GHI = GHI[GHI.index.month.isin(meses_invierno)]

fechas = GHI.index
fechas = fechas  #+ pd.Timedelta(minutes=2, seconds=30)
DOY = fechas.dayofyear
HRA = fechas.hour
MIN = fechas.minute
YEA = fechas.year
CSZ, fn, DELTArad, Wrad, EcTmin, AZrad = calcular_variables_solares(
    LATdeg, LONdeg, DOY, HRA, MIN, YEA, UTC)
CSZ[CSZ < 0] = 0
CS = 1361
# Calculo radiacion TOA
Goh = CS * fn * CSZ
Goh[CSZ < 0] = 0
################################################
print(GHI)

df_gti = pd.DataFrame({
    'GHI': GHI['GHI(W/m2)'],
    'Goh': Goh,
    'CSZ': CSZ,
    'fn': fn,
    'Wrad': Wrad,
})
print(df_gti.head())

df_antes = df_gti[df_gti.index < fecha_lim]
df_antes['GHI'] = df_antes['GHI'].shift(1)  # -1 paso = -5 min
df_despues = df_gti[(df_gti.index >= fecha_com_2024)
                    & (df_gti.index <= fecha_fin_2024)]

# plt.figure(figsize=(12, 6))
# plt.scatter(df_antes.CSZ, df_antes.GHI, s=3, alpha=0.5)
# plt.xlabel('CSZ')
# plt.ylabel('GHI (W/m2)')
# plt.title('GHI vs CSZ (antes del cambio)')
# plt.grid()
# plt.figure(figsize=(12, 6))
# plt.scatter(df_despues.CSZ, df_despues.GHI, s=3, alpha=0.5)
# plt.xlabel('CSZ')
# plt.ylabel('GHI (W/m2)')
# plt.title('GHI vs CSZ (después del cambio)')
# plt.grid()
# plt.show()

# plt.figure(figsize=(12, 6))
# plt.plot(df_antes.index, df_antes.GHI, label='Antes del cambio')
# plt.plot(df_despues.index, df_despues.GHI, label='Después del cambio')
# plt.xlabel('Fecha')
# plt.ylabel('GHI (W/m2)')
# plt.title('GHI vs Fecha')
# plt.legend()
# plt.grid()
# plt.show()

dias_2023 = [
    '2023-10-14', '2023-10-13', '2023-10-08', '2023-12-08', '2023-11-26',
    '2023-11-23'
]
dias_2024 = ['2024-10-02', '2024-10-03', '2024-10-19', '2024-10-20']

plt.figure(figsize=(15, 10))
plt.plot(df_antes.index, df_antes.GHI, label='Antes del cambio')
plt.plot(df_despues.index, df_despues.GHI, label='Después del cambio')

for dia in dias_2023 + dias_2024:
    wrad_dia = df_gti['Wrad'][dia]
    idx_noon = np.abs(wrad_dia).idxmin()
    plt.axvline(idx_noon, color='red', alpha=0.5)

    csz_dia = df_gti['CSZ'][dia]
    plt.plot(csz_dia.index, csz_dia * 1000, color='black', alpha=0.3)

plt.ylabel('GHI (W/m2)')
plt.xlabel('Fecha')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()
