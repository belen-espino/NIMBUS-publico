"""
Procesamiento y control de calidad de irradiancia global horizontal (GHI).

Lee los datos crudos de los piranómetros de la estación meteorológica de la planta,
calcula variables solares (ángulo cenital, irradiancia extraterrestre, etc.),
aplica filtros de calidad (límites BSRN, valores negativos, zonas sombreadas)
y guarda la GHI procesada en un archivo CSV.

Funciones principales del flujo
--------------------------------
1. Lectura y concatenación de archivos semanales de datos crudos.
2. Cálculo de ángulos solares y variables derivadas (CSZ, IET, altitud solar).
3. Visualización exploratoria: GHI vs tiempo, GHI vs CSZ, diagrama solar, matriz de datos, ktp vs cosz.
4. Filtrado de datos:
    - Valores con CSZ < 0 (noche).
    - Valores con CSZ < 0.12 (cercanos a la noche).
    - Valores por encima del límite BSRN.
    - Valores negativos durante el día.
    - Períodos con sombra (solo CT2).
    - Valores con ktp > 0.85 (condiciones extremadamente claras).
5. Exportación de GHI procesada a CSV.

Parámetros configurables
------------------------
CT : str
    Estación a procesar. Opciones: 'CT1' o 'CT2'.
RUTA : str
    Ruta raíz donde se encuentran los datos de entrada y salida.
LATdeg, LONdeg : float
    Coordenadas geográficas de la estación de la planta
    (config.LATdeg / config.LONdeg, leídas de Datos/privado.json).
UTC : int
    Diferencia horaria respecto a UTC. Valor: -3 (Uruguay).

Outputs
-------
CSV con GHI procesada guardado en:
    {RUTA}/Datos_procesados/GHI_{CT}_etiqueta_al_final.csv

Referencias
-----------
Límites de calidad BSRN:
    Long, C.N. & Shi, Y. (2008). An Automated Quality Assessment and Control
    Algorithm for Surface Radiation Measurements. The Open Atmospheric
    Science Journal, 2, 23-37.

Autores
-------
Belén

Historial
---------
[2026/03/06] - primer version - Belén
[2026/05/18] - revisión de filtros y gráficos - Belén
[2026/06/05] - actualización de filtro ktp - Belén 
[2026/06/25] - saco filtro fd
[2026/09/21] - agrego filtro de ruido (GHI < 5)y guardo CSZ - Belén
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import os


import os
import pandas as pd
import plotly.express as px
import numpy as np
from recurso_solar.utils.variables_solares import *
from recurso_solar.utils.programas_Agustin.FunPy.ver_datos_graficas import *
from pvlib import solarposition, irradiance, atmosphere
from recurso_solar.utils.utils_general import concatenar_dfs, set_plot_style
from recurso_solar.utils.utils_solar import limite_GHI, fraccion_difusa_ruiz_arias
import matplotlib.pyplot as plt
from config import LONdeg, LATdeg, LIM_COSZ

set_plot_style()

# Corrijo corrimiento datos, esto se determino visualmente
fecha_lim = '2023-12'
shift = 2

# True para guardar archivo de datos
save = False

# Defino si trabajo con estación 1 o 2
CT = 'CT2'

# Limite para filtrado
ktp_lim = 0.90

# Defino rutas y leo datos de GHI
RUTA = rutas.DATOS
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

# df_temps = df[saco_cols]
# df_temps.to_csv(os.path.join(rutas.DATOS_PROCESADOS, f'temperaturas.csv'))

df.drop(columns=saco_cols, inplace=True)
# No tengo muy claro porqué, pero a veces aparecen duplicados
df = df.drop_duplicates(subset="Fecha", keep="last")
df.set_index("Fecha", inplace=True)
df.index = pd.to_datetime(df.index)
df = df.sort_index()

# Aplico corrimiento a los datos anteriores a fecha_lim
mask = df.index < fecha_lim
df.loc[mask] = df.loc[mask].shift(shift)

cant_datos = pd.DataFrame(columns=['Cant datos'])
cant_datos.loc['original'] = df[
    f'{NOMBRE_PLANTA} - Meteo {CT} - PIRANOMETRO ESTACION METEO (W/m2)'].notna().sum()

# Defino indice de fechas y calculo posicion solar
fechas = df.index
fechas = fechas - pd.Timedelta(minutes=2, seconds=30)
fechas = fechas.tz_localize(
    'America/Montevideo')  # Asegurar que las fechas tengan zona horaria
solar_var = solarposition.get_solarposition(fechas, LATdeg, LONdeg, 50)
solar_zenith = solar_var['zenith']
solar_azimuth = solar_var['azimuth']
solar_azimuth = (
    (-solar_azimuth + 180) % 360) - 180  # Paso a convencion N = 0° Este = -90°
cos_z = np.cos(np.radians(solar_var['zenith']))
I0n = pvlib.irradiance.get_extra_radiation(fechas)

cos_z.index = df.index  # Asegurar que el índice de cos_z coincida con el de df
I0n.index = df.index  # Asegurar que el índice de I0n coincida con el de df
solar_var.index = df.index  # Asegurar que el índice de solar_var coincida con el de df
solar_azimuth.index = df.index  # Asegurar que el índice de solar_azimuth coincida con el de df
solar_zenith.index = df.index  # Asegurar que el índice de solar_zenith coincida con el de df

CS = 1361  # Constante Solar
df['CSZ'] = cos_z
# Irradiancia extraterrestre en horizontal
df['G0h'] = I0n * cos_z
df.loc[df['G0h'] < 0, 'G0h'] = 0

### Grafica GHI vs tiempo y GHI vs CSZ

# Crear el gráfico con ambas columnas en el eje Y
df['CSZ_factor'] = df['CSZ'] * 1100
# fig = px.line(
#     df,
#     x=df.index,
#     # Pasamos una lista con las dos columnas que queremos graficar
#     y=[f"{NOMBRE_PLANTA} - Meteo CT1 - PIRANOMETRO ESTACION METEO (W/m2)", "CSZ_factor"],
#     labels={
#         "index": "Fecha",
#         "value": "GHI (W/m²)",  # Nombre para el eje Y (común para ambas)
#         "variable": "Sensor / Variable"  # Título para la leyenda
#     })

# # Personalización
# fig.update_traces(marker=dict(
#     size=2, opacity=0.7))  # Opacity ayuda si hay muchos puntos solapados
# fig.update_layout(
#     width=1000,
#     height=600,
#     template="plotly_white",
#     legend=dict(
#         title="Variables",
#         orientation=
#         "h",  # Leyenda horizontal (opcional, para ahorrar espacio vertical)
#         yanchor="bottom",
#         y=1.02,
#         xanchor="right",
#         x=1))

# fig.show()

# # Crear el gráfico con ambas columnas en el eje Y
# fig = px.scatter(
#     df,
#     x=df.index,
#     # Pasamos una lista con las dos columnas que queremos graficar
#     y=[f"{NOMBRE_PLANTA} - Meteo CT1 - PIRANOMETRO ESTACION METEO (W/m2)", "IET"],
#     labels={
#         "index": "Fecha",
#         "value":
#         "Irradiancia (W/m²)",  # Nombre para el eje Y (común para ambas)
#         "variable": "Sensor / Variable"  # Título para la leyenda
#     })

# fig.update_traces(marker=dict(
#     size=2, opacity=0.7))  # Opacity ayuda si hay muchos puntos solapados
# fig.update_layout(
#     width=1000,
#     height=600,
#     template="plotly_white",
#     legend=dict(
#         title="Variables",
#         orientation=
#         "h",  # Leyenda horizontal (opcional, para ahorrar espacio vertical)
#         yanchor="bottom",
#         y=1.02,
#         xanchor="right",
#         x=1))

# fig.show()

# Crear el gráfico
aux = df[df.CSZ >= 0]
CSZ_a = aux.CSZ

# Aplico limite superior del BSRN y grafico
limite_BSRN = limite_GHI(CSZ_a)
plt.rcParams.update({
    'font.size': 13 + 2,
    'axes.labelsize': 15 + 2,
    'xtick.labelsize': 13 + 2,
    'ytick.labelsize': 13 + 2,
    'legend.fontsize': 13 + 2,
})
plt.figure(figsize=(8, 5))
plt.scatter(aux.CSZ,
            aux[f"{NOMBRE_PLANTA} - Meteo {CT} - PIRANOMETRO ESTACION METEO (W/m2)"],
            s=1,
            alpha=0.2)
plt.plot(CSZ_a, limite_BSRN, color='red', label='Límite BSRN')
plt.xlabel('CSZ')
plt.ylabel('GHI (W/m²)')
plt.tight_layout()
# plt.title(f"GHI vs CSZ ({CT})")
plt.legend()
plt.show()

# Leo GHI y aplico filtros de CSZ, limites de BSRN y valores negativos
GHI = df[f'{NOMBRE_PLANTA} - Meteo {CT} - PIRANOMETRO ESTACION METEO (W/m2)'].copy()

# Grafico matriz de datos y diagrama solar
graficar_datos_estacion(GHI, df.index, 5, f'{CT} ', -3, 'GHI', 1100)

# 2 = disponible, 1 = estaba disponible pero se descartó, 0 = nunca estuvo disponible
huecos = pd.Series(2, index=GHI.index)
huecos[GHI.isna()] = 0
GHI[cos_z < 0] = np.nan
cant_datos.loc['cos_lt_0'] = GHI.notna().sum()
GHI[cos_z < LIM_COSZ] = np.nan
huecos.loc[(cos_z > 0) & (
    cos_z < LIM_COSZ
)] = 1  # valor 1 para valores que estaban disponibles pero los descarto
cant_datos.loc['cos_lt_0.12'] = GHI.notna().sum()
limite_BSRN = limite_GHI(cos_z)
GHI.loc[GHI > limite_BSRN] = np.nan
GHI.loc[(GHI <= 0) & (cos_z >= 0)] = np.nan
huecos.loc[GHI > limite_BSRN] = 1
huecos.loc[(GHI <= 0) & (cos_z >= 0)] = 1

cant_datos.loc['BSRN'] = GHI.notna().sum()

if CT == 'CT2':
    # Definir el rango de fechas
    start = "2024-12-12 13:40"
    end = "2024-12-16 12:45"

    # Eliminar (poner NaN) en la columna específica dentro del rango
    GHI.loc[start:end] = np.nan
    huecos.loc[start:end] = 1

diagrama_solar(GHI, df.index, 5, f'{CT}', LATdeg, LONdeg, 0, 'Etc/GMT+3')

# Altura solar para zonas sombreadas
alt_sol_rad = np.arcsin(cos_z)
alt_sol = np.rad2deg(alt_sol_rad)

if CT == 'CT2':
    # En estacion 2 elimino zona sombreada

    eliminar1 = (solar_azimuth > 65) & (solar_azimuth < 72) & (alt_sol < 65)
    eliminar2 = (solar_azimuth > 80) & (alt_sol < 35) & (solar_azimuth < 100)
    GHI.loc[eliminar1] = np.nan
    GHI.loc[eliminar2] = np.nan
    huecos.loc[eliminar1] = 1
    huecos.loc[eliminar2] = 1
    graficar_datos_estacion(GHI, df.index, 5, f'{NOMBRE_PLANTA} - {CT}', -3, 'GHI',
                            1100)
    diagrama_solar(GHI, df.index, 5, f'{NOMBRE_PLANTA} - {CT}', LATdeg, LONdeg, 0,
                   'Etc/GMT+3')

cant_datos.loc['diag_solar'] = GHI.notna().sum()

# Aplico filtros ktp < 0.85
ghi = GHI.copy()
ghi.index = fechas
solar_var.index = fechas
I0n.index = fechas
m = atmosphere.get_relative_airmass(solar_var['zenith'], 'young1994')
kt_mio = irradiance.clearness_index(ghi,
                                    solar_var['zenith'],
                                    I0n,
                                    min_cos_zenith=LIM_COSZ)
ktp = kt_mio / (1.031 * np.exp(-1.4 / (0.9 + 9.4 / m)) + 0.1)

ktp.index = df.index
kt_mio.index = df.index

GHI.loc[(ktp > ktp_lim)] = np.nan
huecos.loc[(ktp > ktp_lim)] = 1
cant_datos.loc[f'ktp_gt_{ktp_lim}'] = GHI.notna().sum()

graficar_datos_estacion(huecos, df.index, 5, f'{NOMBRE_PLANTA} - {CT} - huecos', -3,
                        'huecos', 2)
plt.show()

# Para guardado dejo los valores de la noche en 0
GHI[(GHI < 5) & (cos_z >= 0)] = np.nan
huecos[(GHI < 5) & (cos_z >= 0)] = 1
cant_datos.loc[f'GHI < 5'] = GHI.notna().sum()

print(f"Cantidad de datos después de cada filtro - {CT}:")
print(cant_datos)

GHI[cos_z < 0] = 0

# Graficos post procesamiento
plt.figure()
plt.scatter(df.index, GHI, s=5, label='GHI filtrada')
plt.xlabel('Fecha')
plt.ylabel('GHI (W/m²)')

plt.figure()
plt.scatter(cos_z, GHI, s=3, label='GHI filtrada', alpha=0.4)
plt.xlabel('CSZ')
plt.ylabel('GHI (W/m²)')

plt.figure(figsize=(8, 5))
plt.scatter(cos_z, ktp, s=2, alpha=0.4)
plt.scatter(cos_z[ktp > ktp_lim],
            ktp[ktp > ktp_lim],
            s=2,
            color='red',
            label=f'ktp > {ktp_lim}')
plt.legend()
plt.xlabel('CSZ')
plt.ylabel('ktp')

plt.show()

graficar_datos_estacion(GHI, df.index, 5, f'{CT} - post procesamiento', -3,
                        'GHI', 1100)

diagrama_solar(GHI, df.index, 5, f'{CT} - post procesamiento', LATdeg, LONdeg,
               0, 'Etc/GMT+3')

df_guardar = pd.DataFrame({
    'GHI(W/m2)': GHI,
    'CSZ': cos_z,
}, index=GHI.index)
# Guardo la GHI procesada
out_dir = rutas.DATOS_PROCESADOS
if save:
    df_guardar.to_csv(
        os.path.join(out_dir, f'GHI_{CT}_etiqueta_al_final_v10.csv'))

# Resumen de las columnas del excel para tener a mano
"""columnas excel

Index(['Fecha', '<planta> - Meteo CT1 - PIRANOMETRO ESTACION METEO (W/m2)',
       '<planta> - Meteo CT2 - PIRANOMETRO ESTACION METEO (W/m2)',
       '<planta> - Meteo CT1 - PIRANOMETRO NORTE (W/m2)',
       '<planta> - Meteo CT1 - PIRANOMETRO SUR (W/m2)',
       '<planta> - Meteo CT2 - PIRANOMETRO NORTE (W/m2)',
       '<planta> - Meteo CT2 - PIRANOMETRO SUR (W/m2)',
       '<planta> - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)',
       '<planta> - Meteo CT2 - METEO TEMPERATURA AMBIENTE (ºC)',
       '<planta> - Meteo CT1 - SENSOR TEMPERATURA DE CELDA MEDIO (ºC)',
       '<planta> - Meteo CT1 - SENSOR TEMPERATURA DE CELDA SUR  (ºC)',
       '<planta> - Meteo CT1 - SENSOR TEMPERATURA NORTE (ºC)',
       '<planta> - Meteo CT2 - SENSOR TEMPERARTURA NORTE (ºC)',
       '<planta> - Meteo CT2 - SENSOR TEMPERATURA DE CELDA MEDIO (ºC)',
       '<planta> - Meteo CT2 - SENSOR TEMPERATURA DE CELDA SUR (ºC)',
       '<planta> - Meter Satec PPC - POTENCIA ACTIVA EXPORTADA (kW)',
       '<planta> - Meter Satec PPC - ENERGIA ACTIVA EXPORTADA (kWh)',
       '<planta> - Meter Satec PPC - FACTOR DE POTENCIA',
       '<planta> - PPC - SET POINT ACTUAL POTENCIA ACTIVA (kW)',
       '<planta> - PPC - SET POINT POTENCIA ACTIVA (kW)'],
     dtype='object')
"""
