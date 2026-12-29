import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from recurso_solar.urucon.control_calidad import a_10min_centrado
from pvlib import irradiance, solarposition, atmosphere

from recurso_solar.utils.utils_general import calcular_metricas, set_plot_style
from recurso_solar.utils.utils_solar import fraccion_difusa_ruiz_arias
from config import sitio_planta

set_plot_style(figsize=(10, 10),
               axis_labelsize=12,
               title_size=14,
               legend_size=12)
plot = True
### Leo datos modelo GHI LCIM ###
RUTA_LCIM = rutas.LCIM
df = pd.read_csv(RUTA_LCIM, index_col=0)
df.index = pd.to_datetime(df.index)
df.index = df.index.tz_localize('America/Montevideo',
                                ambiguous='NaT',
                                nonexistent='NaT')
ghi_lcim = df['GHI']
fechas = df.index
solar_var = solarposition.get_solarposition(fechas, sitio_planta.lat,
                                            sitio_planta.lon, 50)
solar_zenith = solar_var['zenith']
cos_z = np.cos(np.radians(solar_var['zenith']))
I0n = irradiance.get_extra_radiation(ghi_lcim.index)
I0h = I0n * cos_z
ghi_lcim.loc[cos_z < 0.1219] = np.nan

### Leo Datos ###
RUTA_MEAS = rutas.DATOS_PROCESADOS
df_meas_1 = pd.read_csv(RUTA_MEAS / 'GHI_CT1_etiqueta_al_final_v9.csv',
                        index_col=0)
df_meas_1.index = pd.to_datetime(df_meas_1.index)
df_meas_1.index = df_meas_1.index.tz_localize('America/Montevideo',
                                              ambiguous='NaT',
                                              nonexistent='NaT')
df_meas_2 = pd.read_csv(RUTA_MEAS / 'GHI_CT2_etiqueta_al_final_v9.csv',
                        index_col=0)
df_meas_2.index = pd.to_datetime(df_meas_2.index)
df_meas_2.index = df_meas_2.index.tz_localize('America/Montevideo',
                                              ambiguous='NaT',
                                              nonexistent='NaT')

# Promedio para tener datos 10-minutales
ghi_meas_1 = df_meas_1['GHI(W/m2)']
ghi_meas_1 = ghi_meas_1.loc[ghi_meas_1 > 5]
ghi_meas_1 = a_10min_centrado(ghi_meas_1)
ghi_meas_2 = df_meas_2['GHI(W/m2)']
ghi_meas_2 = ghi_meas_2.loc[ghi_meas_2 > 5]
ghi_meas_2 = a_10min_centrado(ghi_meas_2)

# Índice común a las tres series
idx_comun = ghi_lcim.index.intersection(ghi_meas_1.index).intersection(
    ghi_meas_2.index)

ghi_lcim = ghi_lcim.loc[idx_comun]
ghi_meas_1 = ghi_meas_1.loc[idx_comun]
ghi_meas_2 = ghi_meas_2.loc[idx_comun]
ghi_mean = (ghi_meas_1 + ghi_meas_2) / 2

metricas_1 = calcular_metricas(ghi_meas_1, ghi_lcim)
metricas_2 = calcular_metricas(ghi_meas_2, ghi_lcim)
metricas_mean = calcular_metricas(ghi_mean, ghi_lcim)
print("Métricas CT1 vs LCIM:")
print(metricas_1)
print("Métricas CT2 vs LCIM:")
print(metricas_2)
print("Métricas Promedio vs LCIM:")
print(metricas_mean)

rmse_1 = metricas_1['rRMSD']
rmse_2 = metricas_2['rRMSD']
rmse_mean = metricas_mean['rRMSD']

kt1 = ghi_meas_1 / I0h
kt2 = ghi_meas_2 / I0h
kt_mean = ghi_mean / I0h
kt_lcim = ghi_lcim / I0h

m_lcim = atmosphere.get_relative_airmass(solar_zenith, 'young1994')

fd_lcim = fraccion_difusa_ruiz_arias(kt_lcim, m_lcim)

# plt.figure()
# plt.scatter(kt_lcim, fd_lcim, s=3, alpha=0.4)
# plt.xlabel('kt')
# plt.ylabel('fd')
# plt.show()

sigma1 = np.std(kt1)
sigma2 = np.std(kt2)
sigma_mean = np.std(kt_mean)
sigma_lcim = np.std(kt_lcim)

if plot:

    # Esta fig en especial podria quedar mejor si borro los parametros estos
    plt.rcParams.update({
        'font.family': 'Liberation Serif',
        'mathtext.fontset': 'stix',
        'axes.labelsize': 8,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 7,
        'figure.dpi': 300,
    })

    ### Graficos RMSE ###
    width = 0.32  # ancho de barra    -> subir = más gordas
    sep = 0.85  # separación entre grupos -> bajar = más juntos

    grupos = [
        (1, [rmse_1, rmse_2]),  # x=1: sensores individuales
        (2, [rmse_mean]),  # x=2: promedio de los dos
    ]

    def offsets(n):
        total = n * width
        return np.linspace(-total / 2 + width / 2, total / 2 - width / 2, n)

    centros = np.arange(len(grupos)) * sep
    pos, vals, means = [], [], []
    for c, (_, valores) in zip(centros, grupos):
        pos += [c + o for o in offsets(len(valores))]
        vals += list(valores)
        means.append(np.mean(valores))

    fig, ax = plt.subplots(figsize=(3.5, 2.8), constrained_layout=True)

    ax.bar(pos,
           vals,
           width=width,
           color='steelblue',
           alpha=0.85,
           edgecolor='black',
           linewidth=0.3)
    ax.plot(centros,
            means,
            color='navy',
            linestyle='--',
            marker='o',
            linewidth=1,
            markersize=4)

    ax.set_xlabel('Number of Averaged GHI Values')
    ax.set_ylabel('Relative RMSD (%)')
    ax.set_xticks(centros)
    ax.set_xticklabels([g[0] for g in grupos])
    ax.set_xlim(centros[0] - sep * 0.6, centros[-1] + sep * 0.6)
    ax.grid(axis='y', alpha=0.3, linewidth=0.4)
    ax.set_axisbelow(True)

    # fig.savefig('ghi_rmsd_bars.pdf')
    plt.show()

    ### SCATTERPLOTS ###
    from matplotlib.colors import LogNorm
    plt.rcParams.update({
        'font.family': 'Liberation Serif',
        'mathtext.fontset': 'stix',
        'axes.labelsize': 8,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 7,
        'figure.dpi': 300,
    })

    # Rango común a las tres figuras (medidas + LCIM)
    lo = min(ghi_meas_1.min(), ghi_meas_2.min(), ghi_mean.min(),
             ghi_lcim.min())
    hi = max(ghi_meas_1.max(), ghi_meas_2.max(), ghi_mean.max(),
             ghi_lcim.max())
    diag = np.linspace(lo, hi, 100)

    # vmax común para que la escala de color sea comparable entre las tres
    def _count_max(x, y):
        hb = plt.figure().gca().hexbin(x,
                                       y,
                                       gridsize=50,
                                       mincnt=1,
                                       extent=(lo, hi, lo, hi))
        m = hb.get_array().max()
        plt.close()
        return m

    vmax = max(_count_max(ghi_meas_1, ghi_lcim),
               _count_max(ghi_meas_2, ghi_lcim),
               _count_max(ghi_mean, ghi_lcim))

    datos = [
        (ghi_meas_1, r'$EM1_h$ (W/m²)', 'em1'),
        (ghi_meas_2, r'$EM2_h$ (W/m²)', 'em2'),
        (ghi_mean, r'$AVG_h$ (W/m²)', 'avg'),
    ]

    # for xdata, xlabel, tag in datos:
    #     fig, ax = plt.subplots(figsize=(3.5, 3.5), constrained_layout=True)

    #     hb = ax.hexbin(
    #         xdata,
    #         ghi_lcim,
    #         gridsize=50,
    #         cmap='magma_r',
    #         norm=LogNorm(vmin=1, vmax=vmax),
    #         mincnt=1,
    #         extent=(lo, hi, lo, hi),
    #     )
    #     ax.plot(diag, diag, 'k--', linewidth=0.8, label='1:1 Line')

    #     ax.set_aspect('equal')
    #     ax.set_xlim(lo, hi)
    #     ax.set_ylim(lo, hi)
    #     ax.set_xlabel(xlabel)
    #     ax.set_ylabel(r'$LCIM_h$ (W/m²)')
    #     ax.legend(frameon=False, loc='upper left')

    #     cb = fig.colorbar(hb, ax=ax)
    #     cb.set_label('Counts', fontsize=14)
    #     cb.ax.tick_params(labelsize=10)

    #     fig.savefig(f'ghi_{tag}_vs_lcim.pdf')
    #     plt.show()

    datos = [
        (ghi_meas_1, r'$EM1_h$ (W/m²)', 'em1'),
        (ghi_mean, r'$AVG_h$ (W/m²)', 'avg'),
    ]

    fig, axes = plt.subplots(1,
                             2,
                             figsize=(3.5, 1.9),
                             constrained_layout=True,
                             sharey=True)
    for ax, (xdata, xlabel, tag) in zip(axes, datos):
        hb = ax.hexbin(xdata,
                       ghi_lcim,
                       gridsize=50,
                       cmap='magma_r',
                       norm=LogNorm(vmin=1, vmax=vmax),
                       mincnt=1,
                       extent=(lo, hi, lo, hi))
        ax.plot(diag, diag, 'k--', linewidth=0.8)
        ax.set_aspect('equal')
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(xlabel)
        ax.grid(True, alpha=0.4, linewidth=0.5)
    axes[0].set_ylabel(r'$LCIM_h$ (W/m²)')
    fig.colorbar(hb, ax=axes, shrink=0.8, label='Counts')
    # fig.savefig('ghi_em1_avg_vs_lcim.pdf')
    plt.show()

    import matplotlib.dates as mdates

    fig, ax = plt.subplots(figsize=(3.5, 2.2), constrained_layout=True)

    ax.plot(ghi_lcim, label=r'$LCIM_h$', linewidth=0.9, color='k', zorder=5)
    ax.plot(ghi_meas_1, label=r'$EM1_h$', linewidth=0.7)
    ax.plot(ghi_meas_2, label=r'$EM2_h$', linewidth=0.7)
    ax.plot(ghi_mean, label=r'$AVG_h$', linewidth=0.7)

    loc = mdates.AutoDateLocator(minticks=3, maxticks=6)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))

    ax.set_xlabel('Time')
    ax.set_ylabel('Irradiance (W/m²)')
    ax.grid(alpha=0.3, linewidth=0.4)
    ax.legend(loc='lower center',
              bbox_to_anchor=(0.5, 1.0),
              ncol=4,
              frameon=False,
              handlelength=1.2,
              columnspacing=1.0)

    # fig.savefig('ghi_timeseries.pdf')
    plt.show()
    raise SystemExit
    ### Graficas variabilidad kt ###
    fig, ax = plt.subplots(figsize=(5, 4))

    barras = ax.bar(['CT1', 'CT2', 'Mean'], [sigma1, sigma2, sigma_mean],
                    width=0.55,
                    color=['#4C72B0', '#DD8452', '#55A868'],
                    edgecolor='white',
                    zorder=3)

    # Valor arriba de cada barra
    ax.bar_label(barras, fmt='%.3f', padding=3, fontsize=10)

    ax.set_ylabel('std(kt)')
    # ax.set_title('Comparación de variabilidad entre CT1, CT2 y Promedio')
    ax.axhline(sigma_lcim,
               color='gray',
               linestyle='--',
               label=f'LCIM (σ  = {sigma_lcim:.3f})',
               zorder=2)

    ax.grid(False)  # apago la grilla global (venía en X e Y)
    ax.grid(axis='y', alpha=0.3)  # dejo solo la horizontal
    ax.set_axisbelow(True)

    # Saco el marco de arriba y derecha
    ax.spines[['top', 'right']].set_visible(False)

    # Un poco de aire arriba para que entre la etiqueta
    ax.set_ylim(0, max(sigma1, sigma2, sigma_mean) * 1.15)

    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(12, 6))
    plt.plot(df_meas_1.index, df_meas_1['GHI(W/m2)'], label='CT1')
    plt.plot(df_meas_2.index, df_meas_2['GHI(W/m2)'], label='CT2')
    plt.plot(ghi_lcim.index, ghi_lcim, label='LCIM', alpha=0.5)
    plt.xlabel('Time')
    plt.ylabel('GHI (W/m²)')
    # plt.title('Comparison of GHI Measurements')
    plt.legend()
    plt.tight_layout()
    plt.show()

    x = np.linspace(ghi_lcim.min(), ghi_lcim.max(), 100)
    plt.figure()
    plt.scatter(ghi_meas_1, ghi_lcim, s=3, alpha=0.5)
    plt.plot(x, x, color='red', linestyle='--', label='1:1 Line')
    # plt.grid()
    plt.xlabel('GHI CT1 (W/m²)')
    plt.ylabel('GHI LCIM (W/m²)')
    # plt.title('GHI CT1 vs LCIM')
    plt.tight_layout()
    plt.legend()
    plt.show()

    plt.figure()
    plt.scatter(ghi_meas_2, ghi_lcim, s=3, alpha=0.5)
    plt.plot(x, x, color='red', linestyle='--', label='1:1 Line')
    # plt.grid()
    plt.xlabel('GHI CT2 (W/m²)')
    plt.ylabel('GHI LCIM (W/m²)')
    # plt.title('GHI CT2 vs LCIM')
    plt.tight_layout()
    plt.legend()
    plt.show()
