"""
Análisis del desfasaje temporal entre la GHI medida y la referencia teórica
de cielo claro, sobre días claros previamente identificados.

Se hacen dos análisis independientes:

1. `deltaTMedioDiaSolar`: para cada día claro, ajusta una gaussiana a la curva
   de GHI en un entorno del mediodía solar y compara la posición del máximo
   ajustado con el mediodía solar teórico (calculado con la ecuación del
   tiempo). Permite ver si el datalogger tiene un offset temporal sistemático.

2. `optimizarShift`: para distintos corrimientos (shifts) de la serie GHI,
   evalúa el rRMSD respecto al modelo de cielo claro McClear, agrupando por
   mes. Identifica el shift óptimo por mes y CT, y muestra su evolución
   temporal.
"""
import sys
from pathlib import Path

sys.path.insert(0,
                str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

from config import LONdeg
from recurso_solar.utils.utils_general import calcular_metricas, set_plot_style

# ---------------------------------------------------------------------------
# Etiquetas
# ---------------------------------------------------------------------------
etiqueta = {'GHI_CT1': 'EM1', 'GHI_CT2': 'EM2'}
colores = {'GHI_CT1': '#0F2A44', 'GHI_CT2': '#F28C28'}


# ---------------------------------------------------------------------------
# Modelo gaussiano (compartido por el ajuste y el plot del ajuste)
# ---------------------------------------------------------------------------
def gauss(x, A, mu, sig, off):
    """Campana gaussiana con offset: A·exp(-(x-mu)²/(2·sig²)) + off."""
    return A * np.exp(-(x - mu)**2 / (2 * sig**2)) + off


# ---------------------------------------------------------------------------
# Mediodía solar teórico (ecuación del tiempo)
# ---------------------------------------------------------------------------
def mediodia_solar(fecha, lon_deg, utc_offset=-3):
    """
    Devuelve el instante (hora reloj local) del mediodía solar para una fecha
    dada, usando la ecuación del tiempo.

    Parameters
    ----------
    fecha : pd.Timestamp
        Día para el que se calcula el mediodía solar.
    lon_deg : float
        Longitud del sitio, negativa al oeste de Greenwich (Montevideo ≈ -56).
    utc_offset : int
        Offset de zona horaria local respecto a UTC (Uruguay: -3).
    """
    n = fecha.dayofyear
    B = np.deg2rad(360 / 365 * (n - 81))
    EoT = 9.87 * np.sin(2 * B) - 7.53 * np.cos(B) - 1.5 * np.sin(B)  # min
    LSTM = 15 * utc_offset  # meridiano horario (UTC-3 -> -45°)
    TC = 4 * (lon_deg - LSTM) + EoT  # corrección temporal, en minutos
    minutos_noon = 12 * 60 - TC  # hora reloj local del tránsito
    return fecha.normalize() + pd.Timedelta(minutes=minutos_noon)


# ---------------------------------------------------------------------------
# Ajuste gaussiano del pico de GHI
# ---------------------------------------------------------------------------
def pico_gaussiano(serie):
    """
    Estima el instante del centro de la campana de GHI ajustando una gaussiana
    a la serie en el entorno del mediodía. Robusto al ruido: el centro proviene
    del ajuste global y no del punto individual de máximo.

    Returns
    -------
    t_max : pd.Timestamp
        Instante del centro de la campana (o idxmax si el ajuste falló).
    popt : np.ndarray | None
        Parámetros [A, mu, sig, off] del ajuste (None si falló).
    t0 : pd.Timestamp | None
        Origen de tiempos usado en el ajuste (None si falló).
    """
    serie = serie.dropna()
    if len(serie) < 5:
        return (serie.idxmax() if len(serie) else pd.NaT), None, None

    t0 = serie.index[0]
    x = (serie.index - t0).total_seconds().values / 60.0  # minutos desde t0
    y = serie.values.astype(float)

    # Centro inicial robusto: media ponderada por altura (centro de masa de la
    # campana), no argmax — así un spike de ruido no nos desvía el p0.
    peso = np.clip(y - np.median(y), 0, None)
    mu0 = np.average(x, weights=peso) if peso.sum() > 0 else x[len(x) // 2]
    p0 = [y.max() - y.min(), mu0, (x[-1] - x[0]) / 4, np.median(y)]

    try:
        popt, _ = curve_fit(gauss, x, y, p0=p0, maxfev=5000)
        mu = popt[1]
        # sanity: el centro debe caer dentro de la ventana
        if x[0] <= mu <= x[-1]:
            return t0 + pd.Timedelta(minutes=float(mu)), popt, t0
    except RuntimeError:
        pass
    return serie.idxmax(), None, None


def _plot_ajuste_gaussiano(serie, popt, t0, noon, t_max, dia):
    """Grafica los datos del día junto con la curva gaussiana ajustada."""
    x_data = (serie.index - t0).total_seconds().values / 60.0
    x_fit = np.linspace(x_data[0], x_data[-1], 300)
    y_fit = gauss(x_fit, *popt)
    t_fit = t0 + pd.to_timedelta(x_fit, unit='m')

    delta = (t_max - noon).total_seconds() / 60

    plt.figure(figsize=(6, 4.8))
    plt.plot(serie.index,
             serie.values,
             'o',
             alpha=0.6,
             label='GHI medido',
             color='#2F5D8A')
    plt.plot(t_fit, y_fit, '#F28C28', lw=2, label='Ajuste gaussiano')
    plt.axvline(noon, color='#F28C28', ls='--', lw=1.5, label='Mediodía solar')
    plt.axvline(t_max, color='#0F2A44', ls='--', lw=1.5, label='Máximo ajuste')
    plt.title(f"{dia.date()}   —   Δt = {delta:+.2f} min")
    plt.xlabel('Hora')
    plt.ylabel('GHI (W/m²)')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(rutas.carpeta(rutas.IMAGENES / 'recurso_solar/ghi') /
                f'ajuste_gauss_{dia}.svg',
                transparent=True)
    plt.show()


# ---------------------------------------------------------------------------
# Análisis de desfasaje día-a-día
# ---------------------------------------------------------------------------
def deltaTMedioDiaSolar(dias_claros, cts, ventana_min=90, plot_ajuste=False):
    """
    Para cada día en `dias_claros`, ajusta una gaussiana a la GHI en una
    ventana de ±`ventana_min` alrededor del mediodía solar teórico y calcula
    el desfasaje Δt = t_max - mediodía_solar (en minutos).

    Parameters
    ----------
    dias_claros : pd.DataFrame
        Datos GHI filtrados a días claros, con una columna por CT.
    cts : list[str]
        Columnas de GHI a procesar (e.g. ['GHI_CT1', 'GHI_CT2']).
    ventana_min : int
        Semiancho (minutos) de la ventana en torno al mediodía solar.
    plot_ajuste : bool
        Si True, grafica el ajuste gaussiano de CT1 por día (lento si hay muchos).

    Returns
    -------
    res : pd.DataFrame
        Indexado por fecha, con columnas `mediodia_solar`, `<ct>_t_max` y
        `<ct>_delta_min` para cada CT.
    """
    resultados = []

    for dia, grupo in dias_claros.groupby(dias_claros.index.normalize()):
        noon = mediodia_solar(dia, LONdeg, utc_offset=-3)

        # Entorno del mediodía solar
        entorno = grupo.loc[
            (grupo.index >= noon - pd.Timedelta(minutes=ventana_min))
            & (grupo.index <= noon + pd.Timedelta(minutes=ventana_min))]

        fila = {'fecha': dia, 'mediodia_solar': noon}
        for ct in cts:
            serie = entorno[ct].dropna()
            if serie.empty:
                fila[f'{ct}_t_max'] = pd.NaT
                fila[f'{ct}_delta_min'] = np.nan
                continue

            t_max, popt, t0 = pico_gaussiano(serie)
            fila[f'{ct}_t_max'] = t_max
            fila[f'{ct}_delta_min'] = (noon - t_max).total_seconds() / 60

            # Inspección visual del ajuste para CT1 (opcional)
            if ct == 'GHI_CT1' and plot_ajuste and popt is not None:
                _plot_ajuste_gaussiano(serie, popt, t0, noon, t_max, dia)

        resultados.append(fila)

    res = pd.DataFrame(resultados).set_index('fecha').sort_index()
    plt.rcParams.update({
        'font.size': 14,
        'axes.labelsize': 16,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 14,
    })
    # Desfasaje vs día del año
    fig, ax = plt.subplots(figsize=(12, 3.6), constrained_layout=True)
    for ct in cts:
        ax.plot(res.index.date,
                res[f'{ct}_delta_min'],
                marker='o',
                ms=4,
                lw=1.5,
                label=etiqueta[ct],
                color=colores[ct])
    ax.axhline(0, color='gray', ls='--', lw=1)
    ax.set_xlabel('Fecha')
    ax.set_ylabel('Δt (min)')
    ax.legend(ncol=2, loc='upper right', frameon=False)
    ax.grid(alpha=0.3)
    carpeta = rutas.carpeta(rutas.IMAGENES / 'recurso_solar/ghi')
    fig.savefig(carpeta / 'delta_T_desfasaje.svg', transparent=True)
    fig.savefig(carpeta / 'delta_T_desfasaje.png', dpi=300, transparent=True)
    plt.show()

    return res


# ---------------------------------------------------------------------------
# Optimización del shift respecto a McClear
# ---------------------------------------------------------------------------
def optimizarShift(cts, dias_claros, shifts=(-1, 0, 1, 2, 3)):
    """
    Para cada CT y cada shift candidato, calcula el rRMSD entre la GHI
    shifteada y McClear, agrupando por mes. Muestra:
      1. rRMSD vs shift, por mes (solo 2023).
      2. Evolución del rRMSD por mes para cada CT y shift.
      3. Evolución del shift óptimo en el tiempo.
    """
    # Métricas para cada (ct, shift, mes)
    resultados = []
    for ct in cts:
        for shift in shifts:
            for nombre, grupo in dias_claros.groupby(
                    dias_claros.index.to_period('M')):
                ghi_shifted = grupo[ct].shift(shift)
                metricas = calcular_metricas(grupo['mc_clear'], ghi_shifted)
                metricas['CT'] = ct
                metricas['mes'] = str(nombre)
                metricas['shift'] = shift
                resultados.append(metricas)

    df_metricas = pd.DataFrame(resultados)
    df_2023 = df_metricas[df_metricas['mes'].str.startswith('2023')]

    # (1) rRMSD vs shift, por mes (2023)
    plt.figure(figsize=(12, 6))
    for ct in cts:
        df_ct = df_2023[df_2023['CT'] == ct]
        for mes, grupo in df_ct.groupby('mes'):
            plt.plot(grupo['shift'],
                     grupo['rRMSD'],
                     marker='o',
                     label=f'{etiqueta[ct]} - {mes}')
    plt.xlabel('Shift (número de filas)')
    plt.ylabel('rRMSD')
    plt.title('rRMSD entre GHI medido y McClear con diferentes shifts')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    # (2) Evolución del rRMSD por mes para cada CT y shift
    plt.figure(figsize=(12, 6))
    for ct in cts:
        df_ct = df_metricas[df_metricas['CT'] == ct]
        for shift, grupo in df_ct.groupby('shift'):
            grupo_sorted = grupo.sort_values('mes')
            plt.plot(grupo_sorted['mes'],
                     grupo_sorted['rRMSD'],
                     marker='o',
                     label=f'{etiqueta[ct]} - shift {shift}')
    plt.xlabel('Mes')
    plt.ylabel('rRMSD')
    plt.title('Evolución del rRMSD por mes para cada CT y shift')
    plt.legend()
    plt.grid()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    plt.rcParams.update({
        'font.size': 13,
        'axes.labelsize': 15,
        'xtick.labelsize': 13,
        'ytick.labelsize': 13,
        'legend.fontsize': 13,
    })

    # (3) Evolución del shift óptimo en el tiempo
    plt.figure(figsize=(12, 6))
    for ct in cts:
        df_ct = df_metricas[df_metricas['CT'] == ct]
        meses, shifts_optimos = [], []
        for mes, grupo in df_ct.groupby('mes'):
            idx_min = grupo['rRMSD'].idxmin()
            meses.append(mes)
            shifts_optimos.append(grupo.loc[idx_min, 'shift'])
        plt.plot(meses, shifts_optimos, marker='o', label=etiqueta[ct])
    plt.xlabel('Mes')
    plt.ylabel('Shift óptimo (número de filas)')
    # plt.title('Evolución del shift óptimo en el tiempo')
    plt.legend()
    # plt.grid()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    return df_metricas


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    set_plot_style()
    # Días claros previamente identificados (guardados como PNG por fecha)
    # (carpeta fuera del repo: ../Imágenes/Abril/comparacion_ghi_mcclear)
    img_path = rutas.RAIZ.parent / 'Imágenes' / 'Abril' / 'comparacion_ghi_mcclear'
    files = os.listdir(img_path)
    fechas_dias_claros = pd.to_datetime([f.replace('.png', '') for f in files],
                                        format='%Y_%m_%d')

    # Carga del dataset combinado GHI + McClear
    df = pd.read_csv(rutas.DATOS_PROCESADOS /
                     "comparacion_ghi_label_right.csv",
                     index_col=0)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    # Vista global: GHI medido (CT1/CT2) y referencia McClear
    plt.figure(figsize=(12, 5))
    plt.plot(df.index, df['GHI_CT1'], label='GHI CT1')
    plt.plot(df.index, df['GHI_CT2'], label='GHI CT2')
    plt.plot(df.index, df['mc_clear'], label='McClear')
    plt.xlabel('Fecha')
    plt.ylabel('GHI (W/m²)')
    plt.title('Comparación GHI medido vs McClear')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Subset de días claros, restringido a las horas centrales (11-14)
    dias_claros = df.loc[df.index.normalize().isin(fechas_dias_claros)]
    dias_claros = dias_claros.loc[(dias_claros.index.hour >= 11)
                                  & (dias_claros.index.hour <= 14)]

    cts = ['GHI_CT1', 'GHI_CT2']

    # Análisis 1: desfasaje temporal vs mediodía solar
    res_delta = deltaTMedioDiaSolar(dias_claros, cts, plot_ajuste=True)

    # Análisis 2: shift óptimo respecto a McClear
    df_metricas = optimizarShift(cts, dias_claros, shifts=[-1, 0, 1, 2, 3])
