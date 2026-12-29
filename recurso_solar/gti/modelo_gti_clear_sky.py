import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import LATITUD_ESTACION, LONGITUD_ESTACION

# Importo librerias necesarias
import matplotlib

matplotlib.use('TkAgg')

import os
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px

from recurso_solar.utils.variables_solares import *
from recurso_solar.utils.programas_Agustin.FunPy.ver_datos_graficas import *
from recurso_solar.utils.utils_general import concatenar_dfs, calcular_metricas
from recurso_solar.utils.utils_solar import fraccion_difusa_ruiz_arias, modelo_ESRA, Kr, TL_media_Norte

from pvlib import solarposition, tracking, irradiance
from pvlib.iam import ashrae
from pvlib.clearsky import detect_clearsky

modelo_sep = 'boland'  # 'boland' o 'ruiz_arias'
# Valores modulo
ancho_panel = 2.382  #m
separacion = 5  #m (aprox)

estacion = 'verano'  # 'verano' o 'invierno' o 'todas'

meses_verano = [12, 1, 2]
meses_invierno = [6, 7, 8]

# Defino rutas y leo datos de GHI

carpeta_GHI = rutas.DATOS_PROCESADOS
CT = 'CT1'
cardinal = 'NORTE'

#############################################
# Leo archivos GTI medidos, hago limpieza y los ordeno por fecha
df = pd.read_csv(rutas.DATOS_PROCESADOS / 'GTI_procesada.csv',
                 index_col=0)
df.index = pd.to_datetime(df.index)
df = df.sort_index()

if estacion == 'verano':
    df = df[df.index.month.isin(meses_verano)]
elif estacion == 'invierno':
    df = df[df.index.month.isin(meses_invierno)]

GTI_medido = df[f'GTI_{CT}_{cardinal}']
#############################################

#############################################
# Calculo fecha y variables solares necesarias para modelar GTI
fechas = df.index
fechas = fechas - pd.Timedelta(minutes=2, seconds=30)
LATdeg = LATITUD_ESTACION  # estación meteo (Datos/privado.json)
LONdeg = LONGITUD_ESTACION
DOY = fechas.dayofyear
HRA = fechas.hour
MIN = fechas.minute
YEA = fechas.year
UTC = -3
CSZ, fn, DELTArad, Wrad, EcTmin, AZrad = calcular_variables_solares(
    LATdeg, LONdeg, DOY, HRA, MIN, YEA, UTC)
CSZ[CSZ < 0] = 0
df['CSZ'] = CSZ
df['fn'] = fn
df['AZrad'] = AZrad
CS = 1361
#############################################

# Modelo cielo claro
m = Masa_de_aire(CSZ, pcoef=None)
m[CSZ == 0] = np.nan
df['kr'] = Kr(m)
df['tl'] = df.index.month.map(TL_media_Norte)
# GHI de modelo de cielo claro ESRA
ghi = modelo_ESRA(m, df.kr, df.tl, fn, CSZ)[0]
ghi[CSZ == 0] = 0  # Filtro que en la noche sea cero
ghi[ghi <
    0] = np.nan  # Algunos días tenía ghi < 0 de día, no se supone que esto ya había pasado test de calidad?
#############################################

#############################################
# Modelo ghi para identificar dias claros
ghi_medido = pd.read_csv(f'{carpeta_GHI}/GHI_{CT}_etiqueta_al_final.csv',
                         index_col=0)
# Calculo fecha y variables solares necesarias para modelar GTI
ghi_medido.index = pd.to_datetime(ghi_medido.index)
if estacion == 'verano':
    ghi_medido = ghi_medido[ghi_medido.index.month.isin(meses_verano)]
elif estacion == 'invierno':
    ghi_medido = ghi_medido[ghi_medido.index.month.isin(meses_invierno)]
ghi_medido[CSZ < 0] = 0  # Filtro que en la noche sea cero
ghi_medido[ghi_medido < 0] = np.nan
#############################################
ghi_medido_res = ghi_medido.squeeze().resample('5min').mean()
ghi_res = ghi.squeeze().resample('5min').mean()

# Quedarte solo con timestamps donde ambos tienen datos
mask = ghi_medido_res.notna() & ghi_res.notna()

# Correr por segmentos continuos para evitar los huecos grandes
is_clear = pd.Series(False, index=ghi_medido_res.index)

for _, grupo in mask.groupby((~mask).cumsum()):
    bloque = grupo[grupo]
    if len(bloque) > 60:  # al menos 60 registros (~5 horas)
        idx = bloque.index
        is_clear.loc[idx] = detect_clearsky(ghi_medido_res.loc[idx],
                                            ghi_res.loc[idx],
                                            idx,
                                            window_length=15)

mask_clear = is_clear & (ghi_medido_res > 0)
dias_claros = ghi_medido_res[mask_clear].index

ghi = ghi.loc[dias_claros]
df = df.loc[dias_claros]
CSZ_claros = df['CSZ']

print(ghi.size, len(df), CSZ_claros.size)

# Calculo radiacion TOA
Goh = CS * df.fn * CSZ_claros
Goh[CSZ_claros < 0] = 0

kt_mio = ghi / Goh

#############################################
# Angulos de pvlib
times = df.index.tz_localize('America/Montevideo')
solpos = solarposition.get_solarposition(times, LATdeg, LONdeg)
app_zenith = solpos['apparent_zenith'].values  #al final no lo uso

solar_zenith = np.rad2deg(np.arccos(df.CSZ))
solar_az = np.rad2deg(df.AZrad)

# Pendiente
desnivel = 12  # metros aprox
distancia_NS = 435.5  # metros aprox, ajustá con el dato real
pendiente_grados = np.degrees(np.arctan(desnivel / distancia_NS))
print('pendiente grados:', pendiente_grados)

slope_azimuth = 90  # Baja hacia el este
axis_azimuth = 180  # Eje Norte Sur
cross_axis_tilt = tracking.calc_cross_axis_tilt(slope_azimuth,
                                                pendiente_grados, axis_azimuth,
                                                0)

# Calculo angulos de seguimiento con backtracking
truetracking_angles = tracking.singleaxis(
    apparent_zenith=
    solar_zenith,  #uso el zenit normal porque me esta dando mejor que el aparente
    solar_azimuth=solar_az,
    axis_tilt=pendiente_grados,
    axis_azimuth=180,
    backtrack=True,
    gcr=ancho_panel / separacion,
    max_angle=(-50, 50),
    cross_axis_tilt=-pendiente_grados)
#############################################

# plt.figure()
# plt.scatter(CSZ, ghi, s=3, alpha=0.4)
# plt.xlabel('CSZ')
# plt.ylabel('GHI (W/m2)')
# plt.show()
#kt_mio[kt_mio > 0.85] = 0.85 # Confirmar si esta corrección estaba bien

# Elijo que modelo de separacion voy a usar, cuando este definido puedo eliminar esta parte
if modelo_sep == 'boland':
    data = irradiance.boland(ghi,
                             solar_zenith,
                             ghi.index.day_of_year,
                             a_coeff=8.645,
                             b_coeff=0.613,
                             min_cos_zenith=0.065,
                             max_zenith=87)
    dni = data['dni']
    dhi = data['dhi']
    kt = data['kt']

    # plt.scatter(kt_mio, kt)
    # plt.xlabel('kt_mio')
    # plt.ylabel('kt_boland')
    # plt.xlim(-0.1, 1.5)
    # plt.ylim(-0.1, 1.5)
    # plt.show()

elif modelo_sep == 'ruiz_arias':
    # Calculo fracción difusa con el modelo de Ruiz-Arias
    fd = fraccion_difusa_ruiz_arias(kt_mio, m)
    plt.scatter(kt_mio, fd, s=2, alpha=0.3)
    plt.xlabel('kt')
    plt.ylabel('fd')
    plt.xlim(-0.1, 2)
    plt.show()
    # Radiacin difusa calculada con fraccion difusa de Ruiz-Arias
    dhi = ghi * fd
    # Radiacion normal directa calculada a partir de la fraccion difusa
    dni = ((1 - fd) * ghi) / CSZ
    kt_mio[kt_mio < 0] = 0  # Por qué me da algunos menores a cero?

else:
    raise ValueError("Error: modelo_sep debe ser 'boland' o 'ruiz_arias'")

dni_extra = CS * df.fn
# Da muy diferente, hay alguno que está mal, será el mio? :(

# plt.scatter(CSZ, kt_mio, s=0.31, alpha=0.4)
# plt.xlabel('CSZ')
# plt.ylabel('kt_mio')
# plt.ylim(-0.1, 2)
# plt.show()

# Plot de la descomposición de la irradiancia para ver si tiene sentido
irradiancia = pd.DataFrame(
    {
        'ghi': ghi,
        'dni': dni,
        'dhi': dhi,
        'kt': kt,
        'dni_extra': dni_extra,
        'CSZ': df.CSZ
    },
    index=df.index)

i = 200000
j = i + 1000
aux = irradiancia.iloc[i:j]
# plt.figure()
# plt.title('Descomposición de la Irradiancia')
# plt.plot(aux.index, aux.ghi, label='GHI(W/m2)')
# plt.plot(aux.index, aux.dni, label='DNI(W/m2)')
# plt.plot(aux.index, aux.dhi, label='DHI(W/m2)')
# plt.legend()
# plt.xlabel('Fecha')
# plt.ylabel('Irradiancia (W/m2)')
# plt.grid()
# plt.show()
# angulo de incidencia de la radiacion en el modulo
theta = truetracking_angles['aoi']
theta[df.CSZ == 0] = 90
cos_theta = np.cos(np.deg2rad(theta))

# plt.figure()
# plt.title('Ángulo de incidencia (AOI) vs tiempo')
# plt.plot(fechas, theta, label='AOI')
# plt.show()

# Radiacion directa normal (DNI) proyectada sobre el plano del modulo (creo)
iam = ashrae(theta, b=0.06)
Gbi = dni * cos_theta
Gbi = Gbi * iam  # Aplico el IAM para corregir la irradiancia directa proyectada en el plano del modulo
# Radiación difusa calculada con el modelo de Reindl
surface_tilt = truetracking_angles['surface_tilt']
surface_tilt[df.CSZ == 0] = 0

difusa = irradiance.reindl(surface_tilt,
                           truetracking_angles['surface_azimuth'], dhi, dni,
                           ghi, dni_extra, solar_zenith, solar_az)
# Radiació reflejada con albedo constante
rho = 0.20
reflejada = 0.5 * (
    1 - np.cos(np.deg2rad(truetracking_angles['surface_tilt']))) * ghi * rho

# plt.title('Reflejada y difusa')
# plt.plot(irradiancia.index, difusa, label='Difusa')
# plt.plot(irradiancia.index, reflejada, label='Reflejada')
# plt.xlabel('Fecha')
# plt.ylabel('Irradiancia (W/m2)')
# plt.legend()
# plt.grid()
# plt.show()

# Grafica GBI vs tiempo
# plt.title('GBI vs Tiempo')
# plt.plot(irradiancia.index, Gbi)
# plt.xlabel('Fecha')
# plt.ylabel('Irradiancia Gbi (W/m2)')
# plt.xticks(rotation=45)
# plt.grid()
# plt.show()
# Grafica DNI vs CSZ
# plt.title('DNI vs CSZ')
# plt.scatter(CSZ, dni, s=2, alpha=0.3)
# plt.xlabel('CSZ')
# plt.ylabel('DNI (W/m2)')
# plt.show()

# Claculo GTI sumando las componentes directa, difusa y reflejada
GTI = Gbi + difusa + reflejada

# plt.figure()
# plt.title('GTI modelado vs CSZ')
# plt.scatter(CSZ, GTI, s=0.3, alpha=0.4)
# plt.show()
# GTI[GTI > 1500] = np.nan
GTI_medido[GTI_medido < 0] = 0
import numpy as np

print(
    f"Metricas para la estacion {estacion}:\n{calcular_metricas(GTI_medido, GTI)}"
)
df_GTI = pd.DataFrame({
    'GTI': GTI,
    'GTI_medido': GTI_medido,
    'MSK': 0 * GTI
},
                      index=df.index)

# Recta para definir el triangulo de puntos que quiero marcar en el grafico
# recta = 1.0341 * GTI_medido + 145

# df_GTI.loc[(GTI > recta) & (GTI_medido < 645),
#            'MSK'] = 1  # MSK es 1 si esta en el triangulo

df_GTI['periodo'] = np.where(df_GTI.index.hour < 12, 'Mañana', 'Tarde')

fig = px.scatter(
    df_GTI,
    x="GTI_medido",
    y="GTI",
    color="periodo",
    color_discrete_map={
        "Mañana": "red",
        "Tarde": "blue"
    },
    labels={
        "GTI_medido": "GTI medido (W/m²)",
        "GTI": "GTI modelado (W/m²)",
    },
    opacity=0.3,
)
fig.add_scatter(
    x=GTI_medido,
    y=GTI_medido,
    mode="lines",
    name="x=y",
    line=dict(color="black"),
)
fig.update_traces(marker=dict(size=4))
fig.update_layout(title="GTI modelado vs medido - Mañana vs Tarde")
fig.show()
# Crear el gráfico con ambas columnas en el eje Y
fig = px.scatter(
    df_GTI,
    x=df_GTI.index,
    # Pasamos una lista con las dos columnas que queremos graficar
    y=["GTI", "GTI_medido"],
    labels={
        "index": "Fecha",
        "GTI": "GTI (W/m²)",  # Nombre para el eje Y (común para ambas)
        "GTI_medido": "GTI medido (W/m²)"  # Nombre para la segunda columna
    })

mask = (df_GTI["MSK"].to_numpy() == 1)

# Colores para la traza GTI (uno para MSK=0 y otro para MSK=1)
colors_gti = np.where(mask, "#6B8E23", "royalblue")

# Aplicar SOLO a la traza llamada "GTI"
fig.update_traces(
    selector=dict(name="GTI"),
    marker=dict(color=colors_gti)  #, size=4, opacity=0.6)
)
for t in fig.data:
    print(t.name, t.marker.color)
fig.show()

# # Crear el gráfico con ambas columnas en el eje Y
# fig = px.scatter(
#     df_GTI,
#     x=df_GTI.GTI_medido,
#     # Pasamos una lista con las dos columnas que queremos graficar
#     y="GTI",
#     labels={
#         "GTI_medido": "GTI medido (W/m²)",  # Nombre para la segunda columna
#         "GTI": "GTI (W/m²)"  # Nombre para el eje Y (común para ambas)
#     },
#     color='MSK',
#     opacity=0.2,
# )

# fig.add_scatter(
#     x=GTI_medido,
#     y=recta,
#     mode="lines",
#     name="recta",
# )
# fig.add_scatter(
#     x=GTI_medido,
#     y=GTI_medido,
#     mode="lines",
#     name="x=y",
# )
# fig.update_traces(marker=dict(size=4))  # tamaño del punto

# fig.show()

# # Comparo medidas de GHI y GTI
# df_comparacion = pd.DataFrame(
#     {
#         'GHI': ghi,
#         'GTI_medido': GTI_medido,
#         'GTI_modelado': GTI
#     },
#     index=GHI.index)

# # Crear el gráfico con ambas columnas en el eje Y
# fig = px.scatter(
#     df_comparacion,
#     x=df_comparacion.index,
#     # Pasamos una lista con las dos columnas que queremos graficar
#     y=["GHI", "GTI_medido"],
#     labels={
#         "index": "Fecha",
#         "GHI": "GHI (W/m²)",  # Nombre para el eje Y (común para ambas)
#         "GTI": "GTI (W/m²)"  # Nombre para la segunda columna
#     })
# fig.show()

# # Crear el gráfico con ambas columnas en el eje Y
# fig = px.scatter(
#     df_comparacion,
#     x=df_comparacion.GTI_medido,
#     # Pasamos una lista con las dos columnas que queremos graficar
#     y="GTI",
#     labels={
#         "GTI_medido": "GTI (W/m²)",  # Nombre para la segunda columna
#         "GHI": "GHI (W/m²)"  # Nombre para el eje Y (común para ambas)

#     },
#     opacity=0.2,
# )
# fig.update_traces(marker=dict(size=4))  # tamaño del punto

# fig.show()

# df_comparacion[
#     "diff_medido"] = df_comparacion["GHI"] - df_comparacion["GTI_medido"]
# df_comparacion[
#     "diff_modelado"] = df_comparacion["GHI"] - df_comparacion["GTI_modelado"]

# fig = px.line(df_comparacion,
#               x=df_comparacion.index,
#               y=["diff_medido", "diff_modelado"],
#               labels={
#                   "x": "Fecha",
#                   "value": "GHI - GTI",
#                   "variable": "Serie"
#               },
#               title="Diferencia GHI - GTI (Medido y Modelado)")

# fig.show()
