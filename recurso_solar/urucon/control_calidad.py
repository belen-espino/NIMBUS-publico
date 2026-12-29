import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import pandas as pd
import numpy as np
from pvlib import solarposition, irradiance, atmosphere
import matplotlib.pyplot as plt


from recurso_solar.utils.utils_general import calcular_metricas
from config import sitio_planta
import pandas as pd


def a_10min_centrado(serie_5min_fin):
    """
    Convierte una serie de 5 min etiquetada AL FINAL en una de 10 min
    etiquetada AL CENTRO (convención de ghi_lcim).

    Cada salida promedia dos valores de 5 min:
      - etiqueta 10:05  <-  media de (10:05, 10:10)
      - etiqueta 10:15  <-  media de (10:15, 10:20)
      ...
    """
    # closed='right' porque la etiqueta marca el FIN del intervalo:
    #   el bin (10:00, 10:10] agarra los valores 10:05 y 10:10.
    # label='left' deja la etiqueta en el inicio del bin (10:00),
    #   y luego le sumamos 5 min para llevarla al centro (10:05).
    r = serie_5min_fin.resample('10min', closed='right', label='left').mean()
    r.index = r.index + pd.Timedelta('5min')
    return r


if __name__ == '__main__':
    plot = False
    CT = 'CT2'  # Cambiar a 'CT1' para la otra estación

    ### Leo datos modelo GHI LCIM ###
    RUTA_LCIM = rutas.LCIM
    df = pd.read_csv(RUTA_LCIM, index_col=0)
    df.index = pd.to_datetime(df.index)
    df = df.loc[df.index >= '2023-01-01']

    fechas = df.index
    fechas = fechas.tz_localize(
        sitio_planta.tz)  # Asegurar que las fechas tengan zona horaria
    solar_var = solarposition.get_solarposition(fechas, sitio_planta.lat,
                                                sitio_planta.lon, 50)
    solar_zenith = solar_var['zenith']
    solar_azimuth = solar_var['azimuth']
    solar_azimuth = ((-solar_azimuth + 180) %
                     360) - 180  # Paso a convencion N = 0° Este = -90°
    cos_z = np.cos(np.radians(solar_var['zenith']))
    I0n = irradiance.get_extra_radiation(fechas)

    ghi_lcim = df['GHI']

    ### Leo Datos ###
    RUTA_MEAS = f'Datos/Datos_procesados/GHI_{CT}_etiqueta_al_final_v8.csv'
    df_meas = pd.read_csv(RUTA_MEAS, index_col=0)
    df_meas.index = pd.to_datetime(df_meas.index)

    # Promedio para tener datos 10-minutales
    ghi_meas = df_meas['GHI(W/m2)']
    ghi_meas = a_10min_centrado(ghi_meas)

    # Indice común para comparar LCIM y mediciones
    idx_comun = ghi_meas.index.intersection(ghi_lcim.index)
    ghi_meas = ghi_meas.loc[idx_comun]
    ghi_lcim = ghi_lcim.loc[idx_comun]

    print(f"Comparando GHI LCIM con mediciones de {CT}...")
    metricas = calcular_metricas(ghi_meas, ghi_lcim)
    print(metricas)

    if plot:

        ### Graficos LCIM ###
        plt.figure(figsize=(10, 6))
        plt.scatter(cos_z, ghi_lcim, s=2, alpha=0.5)
        plt.xlabel('Cos Zenith')
        plt.ylabel('GHI (W/m²)')
        plt.title('GHI LCIM vs Cos Zenith')
        plt.grid()

        plt.figure()
        plt.plot(fechas, ghi_lcim, label='GHI')
        plt.xlabel('time')
        plt.ylabel('GHI (W/m²)')
        plt.title('GHI LCIM vs time')
        plt.grid()
        plt.show()

        ### Graficos comparativos LCIM vs Medidas ###
        plt.figure(figsize=(10, 6))
        plt.scatter(ghi_meas, ghi_lcim, s=2, alpha=0.5)
        plt.xlabel('GHI Medido (W/m²)')
        plt.ylabel('GHI LCIM (W/m²)')
        plt.title(f'GHI Medido {CT} vs GHI LCIM')
        plt.grid()

        plt.figure()
        plt.plot(ghi_lcim.index, ghi_lcim, label='GHI LCIM')
        plt.plot(ghi_meas.index, ghi_meas, label=f'GHI Medido {CT}')
        plt.xlabel('time')
        plt.ylabel('GHI (W/m²)')
        plt.title(f'GHI vs time para {CT}')
        plt.legend()
        plt.grid()
        plt.show()
