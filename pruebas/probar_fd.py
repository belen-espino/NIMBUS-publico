import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas

import matplotlib

matplotlib.use('TkAgg')

import os
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px

from recurso_solar.utils.variables_solares import *
from recurso_solar.utils.programas_Agustin.FunPy.ver_datos_graficas import *
from recurso_solar.utils.utils_general import concatenar_dfs, calcular_metricas
from recurso_solar.utils.utils_solar import fraccion_difusa_ruiz_arias

from pvlib import solarposition, tracking, irradiance, atmosphere

from config import LATdeg, LONdeg, LIM_COSZ

# Defino rutas y leo datos de GHI
carpeta_solar = rutas.DATOS_SOLARES_CRUDOS
archivos_todos = os.listdir(carpeta_solar)
archivos = [
    file for file in archivos_todos
    if "Informe semanal_202" in file and "$" not in file
]

carpeta_GHI = rutas.DATOS_PROCESADOS
CT = 'CT1'
GHI = pd.read_csv(f'{carpeta_GHI}/GHI_{CT}_etiqueta_al_final_v7.csv',
                  index_col=0)
# GHI = GHI.loc[GHI.index >= '2023-12']

# Calculo fecha y variables solares necesarias para modelar GTI
GHI.index = pd.to_datetime(GHI.index)
# fecha_lim = '2023-12'
# shift = 2

# mask = GHI.index < fecha_lim

# GHI.loc[mask] = GHI.loc[mask].shift(shift)

fechas = GHI.index
fechas = fechas - pd.Timedelta(minutes=2, seconds=30)
DOY = fechas.dayofyear
HRA = fechas.hour
MIN = fechas.minute
YEA = fechas.year
UTC = -3
CSZ, fn, DELTArad, Wrad, EcTmin, AZrad = calcular_variables_solares(
    LATdeg, LONdeg, DOY, HRA, MIN, YEA, UTC)
CSZ[CSZ < 0] = 0
CS = 1361
fechas = fechas + pd.Timedelta(minutes=2, seconds=30)
df_var_solar = pd.DataFrame(index=fechas)
df_var_solar['CSZ'] = CSZ
df_var_solar['fn'] = fn
# Calculo radiacion TOA
Goh = CS * df_var_solar['fn'] * df_var_solar['CSZ']
Goh[df_var_solar['CSZ'] < 0] = 0
# Calculo masa de aire
df_var_solar['m'] = Masa_de_aire(df_var_solar['CSZ'], pcoef=None)

# Copia de GHI para calcular irradiancia con el modelo de Boland
ghi = GHI['GHI(W/m2)'].copy()

ghi[df_var_solar['CSZ'] < 0] = 0  # Filtro que en la noche sea cero
ghi[ghi <
    0] = np.nan  # Algunos días tenía ghi < 0 de día, no se supone que esto ya había pasado test de calidad?

kt_mio = ghi / Goh
kt_mio[
    kt_mio >
    0.85] = 0.85  # Limito kt para evitar valores extremos que arruinen el modelo de fd
df_var_solar['kt_mio'] = kt_mio.values
dni_extra = CS * df_var_solar['fn']

# plt.figure()
# plt.scatter(df_var_solar['CSZ'], df_var_solar['kt_mio'], s=2, alpha=0.3)
# plt.xlabel('kt_mio')
# plt.ylabel('CSZ')
# plt.show()

# plt.plot(ghi.index, ghi, label='GHI medido')
# plt.plot(ghi.index, Goh, label='GHI TOA')
# plt.xlabel('Fecha')
# plt.ylabel('Irradiancia (W/m2)')
# plt.title('Comparación de GHI medido y GHI TOA')
# plt.legend()
# plt.show()

# plt.scatter(CSZ, kt_mio, s=0.31, alpha=0.4)
# plt.xlabel('CSZ')
# plt.ylabel('kt_mio')
# # plt.ylim(-0.1, 2)
# plt.show()

# Calculo fracción difusa con el modelo de Ruiz-Arias
fd = fraccion_difusa_ruiz_arias(df_var_solar['kt_mio'], df_var_solar['m'])
f_ra1_mio = 0.97 - 1.01 * np.exp(-np.exp(3.07 - 6.17 * df_var_solar['kt_mio']))
fd[(fd < 0.05) | (fd > 1.03)] = np.nan

# plt.scatter(kt_mio, f_ra1_mio, s=2, alpha=0.3)
# plt.xlabel('kt')
# plt.ylabel('fd')
# plt.axhline(0, color='red', linestyle='--', label='fd=0')
# plt.legend()
# # plt.xlim(-0.1, 2)
# plt.show()

# fd se vuelve cero cuando a2 + a3 * kt + a4 * m = -2, o sea, a3*kt + a4*m = -5.38
#                              a3: float = -5.84,
#    a4: float = -0.13import numpy as np
a3, a4 = -5.84, -0.13
Z = a3 * df_var_solar['kt_mio'] + a4 * df_var_solar['m']

colores = np.where(Z <= -5.38, 'red', 'green')

# plt.figure()
# plt.scatter(kt_mio, m, c=colores, s=5, alpha=0.5)

# # línea de corte
# kt_line = np.linspace(kt_mio.min(), kt_mio.max(), 100)
# m_line = (-5.38 - a3 * kt_line) / a4
# plt.plot(kt_line, m_line, 'k-', linewidth=2, label='fd = 0')

# plt.xlabel('kt')
# plt.ylabel('m (masa de aire)')
# plt.legend(['fd = 0', 'fd <= 0 (problemático)', 'fd > 0'])
# plt.show()

# REPITO TODO CON VARIABLES DE PVLIB
fechas = fechas - pd.Timedelta(minutes=2, seconds=30)
fechas = fechas.tz_localize(
    'America/Montevideo')  # Asegurar que las fechas tengan zona horaria
solar_var = solarposition.get_solarposition(fechas, LATdeg, LONdeg, 50)
solar_zenith = solar_var['zenith']
# solar_var.index = solar_var.index + pd.Timedelta(minutes=2, seconds=30)
# print(solar_var.head())
cos_z = np.cos(np.radians(solar_var['zenith']))
# print(cos_z.head())
I0n = pvlib.irradiance.get_extra_radiation(fechas)
# I0n.index = I0n.index + pd.Timedelta(minutes=2, seconds=30)
# print(I0n.head())
G0h_pvlib = I0n * cos_z
G0h_pvlib[G0h_pvlib < 0] = 0
# print(G0h_pvlib.head())
m = atmosphere.get_relative_airmass(solar_var['zenith'], 'young1994')
ghi.index = ghi.index.tz_localize('America/Montevideo')
ghi.index = ghi.index - pd.Timedelta(minutes=2, seconds=30)
kt_mio = irradiance.clearness_index(ghi,
                                    solar_var['zenith'],
                                    I0n,
                                    min_cos_zenith=LIM_COSZ)
ktp = kt_mio / (1.031 * np.exp(-1.4 / (0.9 + 9.4 / m)) + 0.1)

f_ra1_mio = 0.97 - 1.01 * np.exp(-np.exp(3.07 - 6.17 * kt_mio))
fd = fraccion_difusa_ruiz_arias(kt_mio, m)
# mask_fd = (kt_mio < 0.85) & (fd >= 0.05) & (fd <= 1.03)
# fd[~mask_fd] = np.nan
fd.loc[fd < 0] = np.nan
# fd.loc[(cos_z < 0.12) & (fd.notna())] = np.nan
f_ra1_mio.loc[f_ra1_mio < 0] = np.nan

# # F7: ajuste polinómico P5 y filtro de outliers a 3σ
# mask_valido = fd.notna() & kt_mio.notna()
# coef = np.polyfit(kt_mio[mask_valido], fd[mask_valido], 5)
# fd_hat = np.polyval(coef, kt_mio)

# sigma = np.sqrt(np.mean((fd_hat[mask_valido] - fd[mask_valido])**2))  # RMSD
# t = (fd_hat - fd) / sigma

# mask_F7 = np.abs(t) < 3
# fd[~mask_F7] = np.nan

mask = cos_z < 0.12
plt.figure
plt.scatter(kt_mio, fd, s=2, alpha=0.3)
# plt.plot([0.6, 0.9], [0.2, 0], 'r-')
# plt.scatter(kt_mio[mask],
#             fd[mask],
#             s=10,
#             color='black',
#             label='cos_z < 0.12',
#             zorder=3)
# mask = (kt_mio >= 0.6) & (kt_mio <= 0.84) & (fd < 0.2 * (0.84 - kt_mio) / 0.24)
mask = (kt_mio >= 0.6) & (kt_mio <= 0.9) & (fd < 0.2 - (2 / 3) *
                                            (kt_mio - 0.6))
mask_2 = ktp > 0.85
# plt.scatter(kt_mio[mask], fd[mask], s=10, color='black', zorder=3)
plt.scatter(kt_mio[mask_2],
            fd[mask_2],
            s=2,
            color='red',
            label='ktp > 0.85',
            zorder=4)
plt.xlabel('kt')
plt.ylabel('fd')
# plt.axhline(0, color='red', linestyle='--', label='fd=0')
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.grid()

plt.figure()
plt.scatter(cos_z, ghi, s=2)
# plt.scatter(cos_z[mask],
#             ghi[mask],
#             s=10,
#             color='black',
#             label='fd raro',
#             zorder=3)
plt.scatter(cos_z[mask_2],
            ghi[mask_2],
            s=3,
            color='red',
            label='ktp > 0.85',
            zorder=4)
plt.xlabel('cos_z')
plt.ylabel('ghi')
plt.legend()
plt.grid()

plt.figure()
plt.scatter(cos_z, kt_mio, s=2)
# plt.scatter(cos_z[mask], kt_mio[mask], s=10, color='black', label='fd raro')
plt.scatter(cos_z[mask_2],
            kt_mio[mask_2],
            s=2,
            color='red',
            label='ktp > 0.85',
            zorder=4)
plt.xlabel('cos_z')
plt.ylabel('kt_mio')
plt.legend()
plt.grid()

plt.figure()
plt.scatter(cos_z, ktp, s=3, zorder=2)
plt.scatter(cos_z[mask_2],
            ktp[mask_2],
            s=3,
            color='red',
            label='ktp > 0.85',
            zorder=4)
plt.xlabel('cos(zenith)')
plt.ylabel('ktp')
plt.legend()
plt.grid()

plt.show()
data = irradiance.boland(ghi,
                         solar_zenith,
                         ghi.index.day_of_year,
                         a_coeff=8.645,
                         b_coeff=0.613,
                         min_cos_zenith=LIM_COSZ,
                         max_zenith=87)

kt = data['kt']
# print(kt)
# plt.scatter(kt, kt_mio, s=2, alpha=0.3)
# plt.xlabel('kt Boland')
# plt.ylabel('kt mio')
# plt.show()

# plt.figure()
# plt.scatter(cos_z, kt_mio, s=2, alpha=0.3)
# plt.xlabel('cos(zenith)')
# plt.ylabel('kt mio')
# plt.show()

# plt.figure()
# plt.plot(I0n.index, I0n, label='I0n')
# plt.plot(Goh.index, Goh, label='Goh')
# plt.plot(G0h_pvlib.index, G0h_pvlib, label='G0h_pvlib')
# plt.xlabel('Fecha')
# plt.ylabel('Irradiancia (W/m2)')
# plt.title('Comparación de G0h y G0h_pvlib')
# plt.legend()
# plt.grid()
# plt.show()

import matplotlib.pyplot as plt
import pandas as pd

timestamps = pd.to_datetime([
    '2023-05-30 10:17:30-03:00',
    '2023-06-29 08:42:30-03:00',
    '2023-08-13 08:57:30-03:00',
    '2023-09-30 13:42:30-03:00',
    '2023-10-04 09:17:30-03:00',
    '2023-12-23 09:27:30-03:00',
    '2024-05-25 13:27:30-03:00',
    '2024-07-09 08:42:30-03:00',
    '2024-07-09 09:52:30-03:00',
    '2024-07-12 09:27:30-03:00',
    '2024-07-17 13:42:30-03:00',
    '2025-03-28 12:22:30-03:00',
    '2025-04-27 11:22:30-03:00',
    '2025-05-22 09:02:30-03:00',
])

# mask = ghi.index.isin(timestamps)
# mask = ghi.index.isin(fd_negativos.index)

# # Plot 1: ghi vs ghi.index
# plt.figure(figsize=(12, 5))
# plt.scatter(ghi.index, ghi, s=5, color='lightblue', label='ghi')
# plt.scatter(ghi.index[mask],
#             ghi[mask],
#             s=30,
#             color='black',
#             label='puntos marcados',
#             zorder=3)
# plt.xlabel('Fecha')
# plt.ylabel('ghi')
# plt.legend()
# plt.grid(alpha=0.3)

# # Plot 2: ghi vs cos_z
# plt.figure(figsize=(8, 6))
# plt.scatter(cos_z, ghi, s=3, color='lightblue', label='ghi')
# plt.scatter(cos_z[mask],
#             ghi[mask],
#             s=30,
#             color='black',
#             label='fd < 0',
#             zorder=3)
# plt.xlabel('cos_z')
# plt.ylabel('ghi')
# plt.legend()
# plt.grid(alpha=0.3)
# plt.show()
