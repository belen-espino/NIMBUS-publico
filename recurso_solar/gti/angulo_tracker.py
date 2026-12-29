"""
Script para comparar el ángulo de seguimiento medido vs el modelado por backtracking,
y visualizar GHI y GTI medidos para un día específico.

Para un día dado:
  1. Lee GHI medido en el CT seleccionado y calcula posición solar (pvlib).
  2. Lee GTI medido en la cara indicada (NORTE/SUR) y aplica limpieza de outliers
     y corrección de shift temporal para datos previos a fecha_lim.
  3. Calcula el ángulo de rotación teórico del tracker con backtracking.
  4. Grafica en dos paneles: GHI/GTI medidos y ángulo modelado vs medido.

Convención de etiquetado: los timestamps de GHI/GTI están al final del intervalo
de 5 min, por eso se restan 2:30 para llevarlos al centro del intervalo antes de
calcular la posición solar.
"""
import sys
from pathlib import Path

sys.path.insert(0,
                str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import os

import matplotlib

matplotlib.use('TkAgg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pvlib
from pvlib import solarposition, tracking

from config import (LATdeg, LONdeg, ancho_panel, separacion, pendiente_grados,
                    slope_azimuth, axis_azimuth, LIM_COSZ)

# ---------------------------------------------------------------------------
# Parámetros del análisis
# ---------------------------------------------------------------------------
carpeta_GHI = rutas.DATOS_PROCESADOS
CT = 'CT1'  # Central de tracking a analizar
cardinal = 'NORTE'  # Cara del panel (NORTE / SUR)
fecha_lim = '2023-12'  # Antes de esta fecha se aplica el shift temporal a GTI
shift = 2  # Nº de pasos a shiftear GTI medido pre-fecha_lim
dia_datos = pd.to_datetime('2023-09-05')

# ---------------------------------------------------------------------------
# Lectura de GHI medido y filtrado al día de interés
# ---------------------------------------------------------------------------
df_ghi = pd.read_csv(f'{carpeta_GHI}/GHI_{CT}_etiqueta_al_final_v7.csv',
                     index_col=0)
df_ghi.index = pd.to_datetime(df_ghi.index)
df_ghi = df_ghi.loc[df_ghi.index.date == dia_datos.date()]
ghi = df_ghi['GHI(W/m2)'].copy()

# ---------------------------------------------------------------------------
# Lectura del ángulo de tracker medido
# ---------------------------------------------------------------------------
angulo = pd.read_csv(rutas.ANGULO_TIEMPO,
                     sep=';',
                     decimal=',',
                     header=None,
                     skipinitialspace=True)
angulo.columns = ['fecha', 'angulo']
angulo['fecha'] = pd.to_datetime(angulo['fecha'])
angulo['angulo'] = pd.to_numeric(angulo['angulo'])
angulo = angulo.set_index('fecha').sort_index()

# ---------------------------------------------------------------------------
# Posición solar
# Etiqueta de GHI/GTI al final del intervalo de 5 min -> restamos 2:30 para
# centrar antes de calcular la posición solar. pvlib requiere tz-aware.
# ---------------------------------------------------------------------------
fechas_centradas = (
    df_ghi.index -
    pd.Timedelta(minutes=2, seconds=30)).tz_localize('America/Montevideo')

solar_var = solarposition.get_solarposition(fechas_centradas,
                                            LATdeg,
                                            LONdeg,
                                            altitude=50)
solar_zenith = solar_var['zenith']
solar_az = solar_var['azimuth']
cos_z = np.cos(np.radians(solar_zenith))

# Restauramos el índice original (naive, al final del intervalo) para
# alinear con los DataFrames de medidas.
solar_zenith.index = df_ghi.index
solar_az.index = df_ghi.index
cos_z.index = df_ghi.index

# ---------------------------------------------------------------------------
# Lectura y limpieza de GTI medido
# ---------------------------------------------------------------------------
df_gti = pd.read_csv(os.path.join(carpeta_GHI, 'GTI_procesada.csv'),
                     index_col=0)
df_gti.index = pd.to_datetime(df_gti.index)
df_gti = df_gti.sort_index()
df_gti = df_gti.loc[df_gti.index.date == dia_datos.date()]

GTI_medido = df_gti[f'GTI_{CT}_{cardinal}']

# Limpieza:
#  - valores muy bajos con sol sobre el horizonte (sensor en sombra/error)
#  - valor espurio fijo en 913 W/m² (basado en observación de los datos)
GTI_medido.loc[(cos_z > 0) & (GTI_medido < 5)] = np.nan
GTI_medido.loc[GTI_medido == 913] = np.nan

# Corrección de desfasaje temporal para datos previos a fecha_lim
mask_pre = GTI_medido.index < fecha_lim
GTI_medido.loc[mask_pre] = GTI_medido.loc[mask_pre].shift(shift)

# ---------------------------------------------------------------------------
# Ángulo del tracker modelado (backtracking)
# ---------------------------------------------------------------------------
cross_axis_tilt = tracking.calc_cross_axis_tilt(slope_azimuth,
                                                pendiente_grados, axis_azimuth,
                                                0)

truetracking_angles = tracking.singleaxis(
    apparent_zenith=solar_zenith,  # zenit real da mejor ajuste que aparente
    solar_azimuth=solar_az,
    axis_tilt=pendiente_grados,
    axis_azimuth=axis_azimuth,
    backtrack=True,
    gcr=ancho_panel / separacion,
    max_angle=(-50, 50),
    cross_axis_tilt=cross_axis_tilt,
)
tracker_theta = truetracking_angles['tracker_theta']
import matplotlib.dates as mdates

plt.rcParams.update({
    'font.size': 13 + 4,
    'axes.labelsize': 15 + 4,
    'xtick.labelsize': 13 + 4,
    'ytick.labelsize': 13 + 4,
    'legend.fontsize': 13 + 4,
})

# Ancho reducido: las 12 h (7-19) ocupaban ~5.05" del eje en la figura de 12",
# más ~1.45" de márgenes (etiquetas y borde) -> ~6.5". La altura se mantiene.
fig, ax = plt.subplots(figsize=(6.5, 6))
ax.plot(-tracker_theta, label='modelo', linewidth=3, color="#0F2A44")
ax.plot(angulo, label='medido', linewidth=3, color="#F28C28")

ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
ax.set_xlim(dia_datos + pd.Timedelta(hours=7),
            dia_datos + pd.Timedelta(hours=19))

ax.set_xlabel('Hora')
ax.set_ylabel('Ángulo de rotación (grados)')
ax.legend()
ax.grid()

# fecha una sola vez, a la derecha del eje x
fecha = tracker_theta.index[0].strftime('%d/%m/%Y')
ax.annotate(
    fecha,
    xy=(1.0, -0.12
        ),  # (x, y) en coordenadas relativas al eje: x=1.0 es el borde derecho
    xycoords='axes fraction',
    ha='right',  # alineado a la derecha
    va='top',
    fontsize=13 + 4,
)

fig.tight_layout()
fig.savefig(
    f'{rutas.IMAGENES}/recurso_solar/ghi/angulo_tracker_{CT}_{cardinal}_{dia_datos.date()}.png',
    dpi=300,
    transparent=True)
plt.show()

# ---------------------------------------------------------------------------
# Gráfica: GHI/GTI y ángulo de tracker (modelado vs medido)
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

ax1.plot(GTI_medido.index,
         GTI_medido,
         color='darkorange',
         label='GTI medido',
         linewidth=3)
ax1.plot(ghi.index, ghi, color='green', label='GHI medido', linewidth=3)
ax1.set_ylabel('Irradiancia (W/m²)')
ax1.legend()
ax1.grid()

ax2.plot(tracker_theta.index,
         -tracker_theta,
         color='steelblue',
         label='Modelo',
         linewidth=3)
ax2.plot(angulo.index, angulo, color='darkorange', label='Medido', linewidth=3)
ax2.set_ylabel('Ángulo de rotación (grados)')
ax2.set_xlabel('Fecha')
ax2.legend()
ax2.grid()

ax1.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
ax1.xaxis.set_major_locator(mdates.HourLocator(interval=2))
ax2.annotate(
    fecha,
    xy=(1.0, -0.12
        ),  # (x, y) en coordenadas relativas al eje: x=1.0 es el borde derecho
    xycoords='axes fraction',
    ha='right',  # alineado a la derecha
    va='top',
    fontsize=13 + 4,
)

# plt.suptitle(
#     f'GTI, GHI y ángulo del tracker - {CT} {cardinal} - {dia_datos.date()}')
plt.tight_layout()
plt.savefig(
    f'{rutas.IMAGENES}/recurso_solar/ghi/angulo_tracker_con_irradiancia_{CT}_{cardinal}_{dia_datos.date()}.png',
    dpi=300,
    transparent=True)
plt.show()
