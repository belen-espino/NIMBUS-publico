import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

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

from config import LATdeg, LONdeg, ancho_panel, separacion, UTC, desnivel, distancia_NS, slope_azimuth, axis_azimuth

from pvlib import solarposition, tracking, irradiance
from pvlib.iam import ashrae
from pvlib.clearsky import detect_clearsky
from pvlib.irradiance import get_total_irradiance

# Config script
modelo_sep = 'boland'  # 'boland' o 'ruiz_arias'
estacion = 'todas'  # 'verano' o 'invierno' o 'todas'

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
mask_1 = df.index < '2023-08'
mask_3 = (df.index >= '2023-08') & (df.index < '2023-11')
mask_5 = (df.index >= '2023-11') & (df.index < '2023-12')
df.loc[mask_1] = df.loc[mask_1].shift(2)
df.loc[mask_3] = df.loc[mask_3].shift(1)
df.loc[mask_5] = df.loc[mask_5].shift(3)

if estacion == 'verano':
    df = df[df.index.month.isin(meses_verano)]
elif estacion == 'invierno':
    df = df[df.index.month.isin(meses_invierno)]

GTI_medido = df[f'GTI_{CT}_{cardinal}']
GTI_medido.loc[GTI_medido == 913] = np.nan
#############################################

#############################################
# Calculo fecha y variables solares necesarias para modelar GTI
fechas = df.index
fechas = fechas - pd.Timedelta(minutes=2, seconds=30)
DOY = fechas.dayofyear
HRA = fechas.hour
MIN = fechas.minute
YEA = fechas.year
CSZ, fn, DELTArad, Wrad, EcTmin, AZrad = calcular_variables_solares(
    LATdeg, LONdeg, DOY, HRA, MIN, YEA, UTC)
CSZ[CSZ < 0] = 0
df['CSZ'] = CSZ
df['fn'] = fn
df['AZrad'] = AZrad
CS = 1361
GTI_medido.loc[(CSZ > 0) & (GTI_medido < 3)] = np.nan
#############################################

# Modelo cielo claro
m = Masa_de_aire(CSZ, pcoef=None)
m[CSZ == 0] = np.nan
df['m'] = m
df['kr'] = Kr(m)
df['tl'] = df.index.month.map(TL_media_Norte)
# GHI de modelo de cielo claro McClear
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

df_mcclear = df_mcclear.resample('5min', label='right').mean()

ghi = df_mcclear['Clear sky GHI']
#############################################

#############################################
# Modelo ghi para identificar dias claros
ghi_medido = pd.read_csv(f'{carpeta_GHI}/GHI_{CT}_etiqueta_al_final.csv',
                         index_col=0)
# Calculo fecha y variables solares necesarias para modelar GTI
ghi_medido.index = pd.to_datetime(ghi_medido.index)
mask_2 = ghi_medido.index < '2023-11'
mask_4 = (ghi_medido.index >= '2023-08') & (ghi_medido.index < '2023-11')
mask_5 = (ghi_medido.index >= '2023-11') & (ghi_medido.index < '2023-12')
ghi_medido.loc[mask_2] = ghi_medido.loc[mask_2].shift(2)
ghi_medido.loc[mask_4] = ghi_medido.loc[mask_4].shift(1)
ghi_medido.loc[mask_5] = ghi_medido.loc[mask_5].shift(3)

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
df_aux = df.copy()
df = df.loc[dias_claros]
CSZ_claros = df['CSZ']
dni_mcclear = df_mcclear['Clear sky BNI'].loc[dias_claros]
dhi_mcclear = df_mcclear['Clear sky DHI'].loc[dias_claros]
fn = df['fn'].loc[dias_claros]
m = df['m'].loc[dias_claros]

df_dias_claros = pd.DataFrame(index=is_clear.index,
                              data={
                                  'is_clear': is_clear,
                                  'ghi_medido': ghi_medido_res,
                                  'ghi_mcclear': ghi_res
                              })
# df_dias_claros.to_csv(
#     rutas.DATOS_PROCESADOS / 'dias_claros_mcclear.csv')
# ghi = ghi.loc[np.isin(ghi.index.date, dias_claros)]
# df = df.loc[np.isin(df.index.date, dias_claros)]
# CSZ_claros = df['CSZ']

# Calculo radiacion TOA
Goh = CS * fn * CSZ_claros
# Goh[CSZ_claros < 0] = 0

kt_mio = ghi / Goh

#############################################
# Angulos de pvlib
times = df.index.tz_localize('America/Montevideo')
solpos = solarposition.get_solarposition(times, LATdeg, LONdeg)
app_zenith = solpos['apparent_zenith'].values  #al final no lo uso

solar_zenith = np.rad2deg(np.arccos(df.CSZ))
solar_az = np.rad2deg(df.AZrad)

# Pendiente
pendiente_grados = np.degrees(np.arctan(desnivel / distancia_NS))
pendiente_grados = 1.356
slope_azimuth = 15.1
axis_azimuth = 0
cross_axis_tilt = tracking.calc_cross_axis_tilt(slope_azimuth,
                                                pendiente_grados, axis_azimuth,
                                                0)

# Calculo angulos de seguimiento con backtracking
truetracking_angles = tracking.singleaxis(
    apparent_zenith=
    solar_zenith,  #uso el zenit normal porque me esta dando mejor que el aparente
    solar_azimuth=solar_az,
    axis_tilt=pendiente_grados,
    axis_azimuth=axis_azimuth,
    backtrack=True,
    gcr=ancho_panel / separacion,
    max_angle=(-50, 50),
    cross_axis_tilt=cross_axis_tilt)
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
    dni = ((1 - fd) * ghi) / CSZ_claros
    kt_mio[kt_mio < 0] = 0  # Por qué me da algunos menores a cero?

else:
    raise ValueError("Error: modelo_sep debe ser 'boland' o 'ruiz_arias'")

dni_extra = CS * df.fn
dni = dni_mcclear
dhi = dhi_mcclear

# Plot de la descomposición de la irradiancia para ver si tiene sentido
irradiancia = pd.DataFrame(
    {
        'ghi': ghi,
        'dni': dni,
        'dhi': dhi,
        'kt': kt_mio,
        'dni_extra': dni_extra,
        'CSZ': df.CSZ
    },
    index=df.index)

# angulo de incidencia de la radiacion en el modulo
theta = truetracking_angles['aoi']
theta[df.CSZ == 0] = 90
cos_theta = np.cos(np.deg2rad(theta))

# plt.figure()
# plt.title('Ángulo de incidencia (AOI) vs tiempo')
# plt.plot(fechas, theta, label='AOI')
# plt.show()

# Radiacion directa normal (DNI) proyectada sobre el plano del modulo (creo)
iam = ashrae(theta, b=0.05)
Gbi = dni * cos_theta
# Gbi = Gbi * iam  # Aplico el IAM para corregir la irradiancia directa proyectada en el plano del modulo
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

# Claculo GTI sumando las componentes directa, difusa y reflejada
GTI = Gbi + difusa + reflejada
models = [
    'isotropic', 'klucher', 'haydavies', 'reindl', 'king', 'perez',
    'perez-driesse'
]
df_gti = pd.DataFrame(index=GTI_medido.index)
df_gti[f'medido_{CT}_{cardinal}'] = GTI_medido

for model in models:
    gti_modelada = get_total_irradiance(surface_tilt,
                                        truetracking_angles['surface_azimuth'],
                                        solar_zenith,
                                        solar_az,
                                        dni,
                                        ghi,
                                        dhi,
                                        dni_extra,
                                        airmass=m,
                                        albedo=rho,
                                        surface_type='grass',
                                        model=model)['poa_global']
    df_gti[model] = gti_modelada

df_gti.to_csv(
    os.path.join(
        rutas.DATOS_PROCESADOS,
        f'GTI_mcclear_diferentes_modelo_{CT}_{cardinal}_v_shift1_2y3.csv'))
# GTI = df_gti['reindl']

print(df.head())
plt.figure()
plt.scatter(GTI.index, GTI, label='GTI modelado', s=3)
for ct in ['CT1', 'CT2']:
    for cardinal in ['NORTE', 'SUR']:
        plt.scatter(df_aux.index,
                    df_aux[f'GTI_{ct}_{cardinal}'],
                    label=f'GTI medido {ct} {cardinal}',
                    s=3)
plt.xlabel('Fecha')
plt.ylabel('GTI (W/m2)')
plt.title('GTI modelado vs GTI medido')
plt.legend()
plt.show()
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

#y ≈ 1.0024x + 288.97
recta = 1.0024 * df_GTI.GTI_medido + 288.97

df_GTI.loc[df_GTI.GTI > recta, 'MSK'] = 1  # MSK es 1 si esta en el triangulo

df_GTI['periodo'] = np.where(df_GTI.index.hour < 12, 'Mañana', 'Tarde')
df_GTI['fecha'] = df_GTI.index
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
    hover_data={"fecha": "|%d/%m/%Y %H:%M"},  # formato de fecha en tooltip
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
    })  # formato de fecha en tooltip)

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
