"""
Comparación de modelos de temperatura de celda y ajuste de parámetros.

Script de pruebas / calibración para decidir qué modelo de temperatura de
celda usar en el modelado de potencia de la planta. Compara contra la
temperatura de celda medida tres modelos (SAPM, PVsyst y NOCT) y ajusta el
coeficiente de pérdidas térmicas u_c del modelo PVsyst (con u_v = 0).

Autores
-------
Belén
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

from pvlib.temperature import sapm_cell, pvsyst_cell

from config import specs_555
from recurso_solar.utils.utils_general import calcular_metricas, plot_scatter_histograma

# --- Config script ---
plot_temperaturas = True
CT = 'CT1'

# ============================================================
#  Funciones
# ============================================================


def TempCeldaNOCT(Ta, GTI, Tnoct=43):
    """Calcula la temperatura de celda con el modelo de Temperatura Nominal de Operación de la Celda (NOCT)

    Args:
        Ta (float): temperatura ambiente (°C)
        GTI (float): Irradiancia en plano inclinado (W/m2)
        Tnoct (float, optional): Temperatura nominal de operación de la celda (°C). Defaults to 43.

    Returns:
        float: Temperatura de celda (°C)
    """
    return Ta + (Tnoct - 20) * GTI / 800


def comparar_temp_celda(medida, modelada, titulo, plot=True):
    """Compara temperatura de celda medida vs. modelada.

    Alinea ambas series por su índice común, imprime las métricas y, si
    ``plot`` es True, grafica el scatter contra la recta y=x.
    """
    common_index = medida.index.intersection(modelada.index)
    med = medida.loc[common_index]
    mod = modelada.loc[common_index]

    print(f"Métricas modelo {titulo}:")
    print(calcular_metricas(med, mod))

    if plot:
        x = np.linspace(0, 70, 100)
        plot_scatter_histograma(med.values,
                                mod.values,
                                xlabel='Temp celda medida (°C)',
                                ylabel='Temp celda modelada (°C)')


def rmse_uc(u_c, temp_cell_medida):
    # No se pasa wind_speed: con u_v=0 el viento no influye en el modelo y
    # así no se descartan instantes sin dato de viento INUMET (NaN).
    t_mod = pvsyst_cell(
        poa_global=GTI_norte_inv,
        temp_air=temp_amb_ct1,
        u_c=u_c,
        u_v=0.0,
        module_efficiency=specs_555['eficiencia'] / 100,
    )
    return np.sqrt(np.nanmean((temp_cell_medida - t_mod)**2))


def modelos_temperatura(gti,
                        temp_amb,
                        temp_cell_medida,
                        v_viento,
                        mask=None,
                        specs=specs_555,
                        nombre='',
                        plot_temperaturas=False):
    """Calcula la temperatura de celda con varios modelos y ajusta u_c.

    Pensada para llamarse una vez por orientación (norte / sur).

    Parameters
    ----------
    gti : pd.Series
        GTI medida en esa orientación [W/m2].
    temp_amb : pd.Series
        Temperatura ambiente [°C].
    temp_cell_medida : pd.Series
        Temperatura de celda medida en esa orientación [°C] (para ajustar u_c).
    v_viento : pd.Series
        Velocidad de viento [m/s].
    mask : pd.Series (bool) or None
        Máscara de calidad booleana indexada por fecha. Si se pasa, las series
        ``gti``, ``temp_amb`` y ``temp_cell_medida`` se recortan a los
        timestamps donde la máscara es True antes del ajuste y la comparación.
        Si es None, se usan todas las muestras. Default None.
    specs : dict
        Specs del módulo (usa 'eficiencia').
    nombre : str
        Etiqueta para el print del ajuste (p. ej. 'norte').
    plot_temperaturas : bool
        Si True, grafica la comparación de temp celda medida vs. modelada para cada modelo y calcula métricas de comparacion.

    Returns
    -------
    temps : pd.DataFrame
        Columnas: sapm, pvsyst_viento, pvsyst_sin_viento, noct, pvsyst_ajustado.
    u_c_opt : float
        Coeficiente u_c ajustado (PVsyst, u_v=0).
    """
    if mask is not None:
        idx = mask.index[mask]
        gti = gti.reindex(idx)
        temp_amb = temp_amb.reindex(idx)
        temp_cell_medida = temp_cell_medida.reindex(idx)
    eta = specs['eficiencia'] / 100

    temp_cell_modelada_samp = sapm_cell(
        poa_global=gti,
        temp_air=temp_amb,
        wind_speed=v_viento,
        a=-3.56,
        b=-0.0750,
        deltaT=3,
    )
    temp_cell_modelada_pvsyst_viento = pvsyst_cell(poa_global=gti,
                                                   temp_air=temp_amb,
                                                   wind_speed=v_viento,
                                                   u_c=25,
                                                   u_v=1.2,
                                                   module_efficiency=eta)
    temp_cell_modelada_pvsyst_sin_viento = pvsyst_cell(poa_global=gti,
                                                       temp_air=temp_amb,
                                                       module_efficiency=eta)
    temp_cell_noct = TempCeldaNOCT(temp_amb, gti)

    # --- Ajuste de u_c (PVsyst, u_v=0) ---
    def rmse_uc(u_c):
        # Sin wind_speed: con u_v=0 el viento no influye y no descarta NaN
        t_mod = pvsyst_cell(poa_global=gti,
                            temp_air=temp_amb,
                            u_c=u_c,
                            u_v=0.0,
                            module_efficiency=eta)
        return np.sqrt(np.nanmean((temp_cell_medida - t_mod)**2))

    res = minimize_scalar(rmse_uc, bounds=(5, 60), method='bounded')
    u_c_opt = res.x
    print(
        f"u_c óptimo ({nombre}) = {u_c_opt:.2f} W/m²K   |   RMSE = {res.fun:.3f} °C"
    )

    temp_cell_ajustada = pvsyst_cell(poa_global=gti,
                                     temp_air=temp_amb,
                                     u_c=u_c_opt,
                                     u_v=0.0,
                                     module_efficiency=eta)

    temps = pd.DataFrame({
        'sapm': temp_cell_modelada_samp,
        'pvsyst_viento': temp_cell_modelada_pvsyst_viento,
        'pvsyst_sin_viento': temp_cell_modelada_pvsyst_sin_viento,
        'noct': temp_cell_noct,
        'pvsyst_ajustado': temp_cell_ajustada,
    })

    if plot_temperaturas:
        comparar_temp_celda(temp_cell_medida, temp_cell_modelada_samp, 'SAPM')
        plt.show()
        comparar_temp_celda(temp_cell_medida, temp_cell_modelada_pvsyst_viento,
                            f'PVSYST (con viento inumet) - {nombre}')
        plt.show()
        comparar_temp_celda(temp_cell_medida,
                            temp_cell_modelada_pvsyst_sin_viento,
                            f'PVSYST (default) - {nombre}')
        plt.show()
        comparar_temp_celda(temp_cell_medida, temp_cell_ajustada,
                            f'PVSYST (ajustado) - {nombre}')
        plt.show()
        comparar_temp_celda(temp_cell_medida, temp_cell_noct,
                            f'NOCT - {nombre}')
        plt.show()

    return temps, u_c_opt


def filtrar_calidad_irradiancia(gti,
                                umbral=400,
                                ventana='15min',
                                var_rel_max=0.10):
    """Filtro de calidad de irradiancia para el ajuste térmico (criterios IEC/NOCT).

    Aplica los dos criterios de las normas IEC para el caso NOCT, recogidos en
    Assessment of PV Module Temperature Models for BIPV (Sustainability, 2022),
    para quedarse solo con instantes en régimen cuasi-estacionario, donde el
    modelo de temperatura estático es válido:

    1. Umbral de irradiancia: descarta G < ``umbral`` W/m2. A baja irradiancia
       la sobre-temperatura es pequeña y queda dominada por el ruido del sensor.
       Como efecto colateral elimina la noche (G ~ 0), que además no aporta
       información sobre u_c (el término alpha*G*(1-eta)/u_c se anula).
    2. Estabilidad de irradiancia: descarta los puntos cuya ventana temporal
       previa de ``ventana`` tuvo una variación relativa (max-min)/max mayor a
       ``var_rel_max``. En esos transitorios (nubes) la inercia térmica del
       módulo hace que la temperatura medida "vaya atrás" del modelo estático.

    La ventana de 15 min (en vez de los 10 de la norma) se justifica por la
    cadencia de muestreo de ~5 min (solo ~3 puntos por ventana de 10 min) y por
    la constante de tiempo térmica del módulo, del orden de 6-9 min, con
    estabilización casi completa cerca de los 15 min (King et al., 2000).

    Parameters
    ----------
    gti : pd.Series
        Irradiancia en el plano [W/m2], indexada por fecha.
    umbral : float
        Irradiancia mínima admitida [W/m2]. Default 400.
    ventana : str
        Tamaño de la ventana de estabilidad (offset de pandas). Default '15min'.
    var_rel_max : float
        Variación relativa máxima admitida en la ventana. Default 0.10 (10%).

    Returns
    -------
    pd.Series (bool)
        Máscara alineada con ``gti``: True = punto válido para el ajuste.
    """
    gti = gti.sort_index(
    )  # rolling con offset temporal requiere índice ordenado

    # Criterio 1: umbral de irradiancia (elimina además la noche)
    mask_umbral = gti >= umbral

    # Criterio 2: estabilidad en la ventana previa (trailing window)
    roll = gti.rolling(ventana)
    var_rel = (roll.max() - roll.min()) / roll.max()
    mask_estable = var_rel <= var_rel_max  # los NaN/inf comparan como False

    return mask_umbral & mask_estable


# ============================================================
#  Lectura de datos
# ============================================================

# Leo  archivo con datos de los inversores
df_inv = pd.read_csv(rutas.DATOS_PROCESADOS / 'inversores_completo.csv',
                     index_col=0)
df_inv.index = pd.to_datetime(df_inv.index)
GTI_norte_inv = df_inv[f'{NOMBRE_PLANTA} - Meteo {CT} - PIRANOMETRO NORTE (W/m2)']
GTI_sur_inv = df_inv[f'{NOMBRE_PLANTA} - Meteo {CT} - PIRANOMETRO SUR (W/m2)']
# Elimino timestamps duplicados que se generan por el reindexado
GTI_norte_inv = GTI_norte_inv[~GTI_norte_inv.index.duplicated()]
GTI_sur_inv = GTI_sur_inv[~GTI_sur_inv.index.duplicated()]

# filtro físico GTI
GTI_norte_inv = GTI_norte_inv.where((GTI_norte_inv >= 0)
                                    & (GTI_norte_inv <= 1500))
GTI_sur_inv = GTI_sur_inv.where((GTI_sur_inv >= 0) & (GTI_sur_inv <= 1500))

# Leo archivo temperaturas
df_temp = pd.read_csv(rutas.TEMPERATURAS,
                      index_col=0)
df_temp.index = pd.to_datetime(df_temp.index)
temp_celda_norte = df_temp[
    f'{NOMBRE_PLANTA} - Meteo {CT} - SENSOR TEMPERATURA NORTE (ºC)']
temp_celda_sur = df_temp[
    f'{NOMBRE_PLANTA} - Meteo {CT} - SENSOR TEMPERATURA DE CELDA SUR  (ºC)']
temp_amb_ct1 = df_temp[
    f'{NOMBRE_PLANTA} - Meteo {CT} - METEO TEMPERATURA AMBIENTE (ºC)']

temp_amb_ct1 = temp_amb_ct1.where((temp_amb_ct1 >= -20) & (temp_amb_ct1 <= 60))

# Leo datos viento
df_viento = pd.read_csv(rutas.VIENTO_INUMET,
                        index_col=0,
                        sep=';')

df_viento.index = pd.to_datetime(df_viento.index)
df_viento = df_viento.loc[df_viento['estacion_id'] == 'Salto G3']

df_var_clim = pd.DataFrame(index=temp_amb_ct1.index)
df_var_clim['temp_amb'] = temp_amb_ct1

# Lleno los valores de viento en df_var_clim. Tengo datos de viento c/1h
# => valor entre 16:30 y 17:25 los lleno con el dato de las 17
claves = (df_var_clim.index + pd.Timedelta('30min')).floor('h')
serie_viento = df_viento['int_viento']
df_var_clim['v_viento'] = serie_viento.reindex(claves).to_numpy()
# Elimino timestamps duplicados que se generan por el reindexado
df_var_clim = df_var_clim[~df_var_clim.index.duplicated()]

# Máscaras filtros temperatura
mask_norte = filtrar_calidad_irradiancia(GTI_norte_inv) & (temp_celda_norte
                                                           >= temp_amb_ct1)
mask_sur = filtrar_calidad_irradiancia(GTI_sur_inv) & (temp_celda_sur
                                                       >= temp_amb_ct1)
# ============================================================
#  Modelos de temperatura de celda
# ============================================================
temps_norte = modelos_temperatura(GTI_norte_inv,
                                  temp_amb_ct1,
                                  temp_celda_norte,
                                  df_var_clim['v_viento'],
                                  plot_temperaturas=plot_temperaturas,
                                  nombre='norte')[0]
temp_celda_sur = modelos_temperatura(GTI_sur_inv,
                                     temp_amb_ct1,
                                     temp_celda_sur,
                                     df_var_clim['v_viento'],
                                     plot_temperaturas=plot_temperaturas,
                                     nombre='sur')[0]
# La serie de t modelada de sur que explota (ajustá el nombre)
sosp = temp_celda_sur[(temp_celda_sur < -50) | (temp_celda_sur > 100)].index

print("GTI sur en esos puntos:")
print(GTI_sur_inv.reindex(sosp).describe())
print("\nViento en esos puntos:")
print(df_var_clim['v_viento'].reindex(sosp).describe())
print("\nTemp amb en esos puntos:")
print(temp_amb_ct1.reindex(sosp).describe())

sosp_norte = temp_celda_norte[(temp_celda_norte < -50) |
                              (temp_celda_norte > 100)].index
print("GTI norte en esos puntos:")
print(GTI_norte_inv.reindex(sosp_norte).describe())
print("\nViento en esos puntos:")
print(df_var_clim['v_viento'].reindex(sosp_norte).describe())
print("\nTemp amb en esos puntos:")
print(temp_amb_ct1.reindex(sosp_norte).describe())
