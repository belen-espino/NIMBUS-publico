import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from recurso_solar.urucon.control_calidad import a_10min_centrado
from itertools import combinations

from recurso_solar.modelo_gti import modelar_gti
from recurso_solar.utils.utils_general import calcular_metricas

############# GTI ###############
RUTA_MEAS = rutas.DATOS_PROCESADOS
matriz_gti = pd.read_csv(RUTA_MEAS / 'matriz_gti_modelo_v2.csv', index_col=0)
matriz_gti.index = pd.to_datetime(matriz_gti.index)
plot = True

#### MEDIDAS ###
cols_meas = ['GTI_CT1_NORTE', 'GTI_CT1_SUR', 'GTI_CT2_NORTE', 'GTI_CT2_SUR']

# Resamplear a 10 min centrado ANTES de calcular promedios
# Resample se hace a todo el gti, medido y modelo
df_matriz_10min = matriz_gti.apply(a_10min_centrado)

df_matriz_meas = df_matriz_10min.copy()
df_matriz_meas = df_matriz_meas[cols_meas]  # solo columnas de medidas
# Promedios de a 2 columnas (6 combinaciones)
for c1, c2 in combinations(cols_meas, 2):
    nombre = f'GTI_AVG_{c1.split("_",1)[1]}_{c2.split("_",1)[1]}'
    df_matriz_meas[nombre] = df_matriz_10min[[c1, c2]].mean(axis=1)

# Promedios de a 3 columnas (4 combinaciones)
for combo in combinations(cols_meas, 3):
    partes = [c.split("_", 1)[1] for c in combo]
    nombre = f'GTI_AVG_{"_".join(partes)}'
    df_matriz_meas[nombre] = df_matriz_10min[list(combo)].mean(axis=1)

# Promedio de las 4 columnas
df_matriz_meas['GTI_AVG_TOTAL'] = df_matriz_10min[cols_meas].mean(axis=1)
print(df_matriz_meas)
print(df_matriz_meas.shape)
print(df_matriz_meas.columns.tolist())
### MODELO ###
# Promedio las dos cols del modelo, despues de resamplear a 10 minutal
df_matriz_modelo = df_matriz_10min.copy()
df_matriz_modelo = df_matriz_modelo[['GTI_CT1', 'GTI_CT2']]
df_matriz_modelo['AVG_MODELO'] = df_matriz_10min[['GTI_CT1',
                                                  'GTI_CT2']].mean(axis=1)
print(df_matriz_modelo)
print(df_matriz_modelo.shape)
print(df_matriz_modelo.columns.tolist())
#################################

############# LCIM ###############
RUTA_LCIM = rutas.LCIM
df_lcim = pd.read_csv(RUTA_LCIM, index_col=0)
df_lcim.index = pd.to_datetime(df_lcim.index)
gti_lcim = modelar_gti(df_lcim,
                       modelo_sep='ruiz_arias',
                       col_ghi='GHI',
                       offset_seg=0)
###################################

# Clasificar columnas por cantidad de GTI promediadas
cols_x1 = [c for c in df_matriz_meas.columns
           if c.startswith('GTI_CT')]  # 4 originales
cols_x2 = [
    c for c in df_matriz_meas.columns
    if c.startswith('GTI_AVG') and c.count('CT') == 2
]
cols_x3 = [
    c for c in df_matriz_meas.columns
    if c.startswith('GTI_AVG') and c.count('CT') == 3
]
cols_x4 = ['GTI_AVG_TOTAL']  # es una sola columna
col_lcim = 'GTI_LCIM'


def rmse(cols, df_matriz_meas=df_matriz_meas, gti_lcim=gti_lcim):
    return [
        calcular_metricas(df_matriz_meas[c], gti_lcim)['rRMSD'] for c in cols
    ]


print("Métricas por cantidad de GTI promediadas (medida):")
for label, cols in [("x1", cols_x1), ("x2", cols_x2), ("x3", cols_x3),
                    ("x4", cols_x4)]:
    print(f"\n{label} ({len(cols)} cols):")
    for c in cols:
        print(f"  {c}: {calcular_metricas(df_matriz_meas[c], gti_lcim)}")
rmse_x1 = rmse(cols_x1)
rmse_x2 = rmse(cols_x2)
rmse_x3 = rmse(cols_x3)
rmse_x4 = rmse(cols_x4)

mean_x1 = np.mean(rmse_x1)
mean_x2 = np.mean(rmse_x2)
mean_x3 = np.mean(rmse_x3)
means = [mean_x1, mean_x2, mean_x3, rmse_x4[0]]

### MODELO ###
rmse_x1_modelo = rmse(['GTI_CT1', 'GTI_CT2'],
                      df_matriz_meas=df_matriz_modelo,
                      gti_lcim=gti_lcim)
rmse_x2_modelo = rmse(['AVG_MODELO'],
                      df_matriz_meas=df_matriz_modelo,
                      gti_lcim=gti_lcim)
means_orange = [np.mean(rmse_x1_modelo), np.mean(rmse_x2_modelo)]
print("Métricas por cantidad de GTI promediadas (modelo):")
for label, cols in [("x1", ['GTI_CT1', 'GTI_CT2']), ("x2", ['AVG_MODELO'])]:
    print(f"\n{label} ({len(cols)} cols):")
    for c in cols:
        print(f"  {c}: {calcular_metricas(df_matriz_modelo[c], gti_lcim)}")

# Armar datos para el plot
y_vals = rmse_x1 + rmse_x2 + rmse_x3 + rmse_x4
y_vals_modelo = rmse_x1_modelo + rmse_x2_modelo

# Plot
width = 0.12
group_gap = 0.3


def calcular_offsets(n):
    total = n * width
    return np.linspace(-total / 2 + width / 2, total / 2 - width / 2, n)


# En x=1 y x=2 conviven barras medidas y del modelo, así que los offsets
# se calculan sobre el total de barras de cada grupo para que no se pisen
offsets_x1 = calcular_offsets(len(rmse_x1) + len(rmse_x1_modelo))
offsets_x2 = calcular_offsets(len(rmse_x2) + len(rmse_x2_modelo))
offsets_x3 = calcular_offsets(len(rmse_x3))
offsets_x4 = calcular_offsets(len(rmse_x4))

# Barras medidas: primeras posiciones de cada grupo
pos = ([1 + o for o in offsets_x1[:len(rmse_x1)]] +
       [2 + o for o in offsets_x2[:len(rmse_x2)]] +
       [3 + o for o in offsets_x3] + [4 + o for o in offsets_x4])

# Barras del modelo: posiciones restantes de x=1 y x=2
pos_modelo = ([1 + o for o in offsets_x1[len(rmse_x1):]] +
              [2 + o for o in offsets_x2[len(rmse_x2):]])

# mismo bloque de rcParams que las otras figuras (definilo una vez arriba del script)
plt.rcParams.update({
    'font.family': 'Liberation Serif',
    'mathtext.fontset': 'stix',
    'axes.labelsize': 8,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'legend.fontsize': 7,
    'figure.dpi': 300,
})

if plot:
    fig, ax = plt.subplots(figsize=(3.5, 2.8), constrained_layout=True)

    ax.bar(pos,
           y_vals,
           width=0.12,
           color='steelblue',
           alpha=0.85,
           edgecolor='black',
           linewidth=0.3,
           label='$LCIM_t$ vs. Measured GTI')
    ax.bar(pos_modelo,
           y_vals_modelo,
           width=0.12,
           color='darkorange',
           alpha=0.85,
           edgecolor='black',
           linewidth=0.3,
           label='$LCIM_t$ vs. Transposed GTI')

    ax.plot([1 - 0.12, 2 - 0.06, 3, 4],
            means,
            color='navy',
            linestyle='--',
            marker='o',
            linewidth=1,
            markersize=4)
    ax.plot([1 + 0.24, 2 + 0.36],
            means_orange,
            color='sienna',
            linestyle='--',
            marker='o',
            linewidth=1,
            markersize=4)

    ax.set_xlabel('Number of Averaged GTI Values')
    ax.set_ylabel('Relative RMSD (%)')
    ax.set_xticks([1, 2, 3, 4])
    ax.set_ylim(20, 23.5)
    handles, labels = ax.get_legend_handles_labels()
    orden = [1, 0]  # barras primero, línea al final
    ax.legend([handles[i] for i in orden], [labels[i] for i in orden],
              framealpha=0.9,
              facecolor='white',
              edgecolor='0.8')
    ax.grid(axis='y', alpha=0.3, linewidth=0.4)
    fig.savefig(rutas.carpeta(rutas.IMAGENES / 'recurso_solar' / 'urucon') / 'barras_gti.png',
                dpi=300, transparent=True)
    plt.show()

from matplotlib.colors import LogNorm  # agregá este import arriba del script

# --- (serie_x, etiqueta, tag) ---
datos = [
    (df_matriz_meas['GTI_CT1_NORTE'], r'$EM1N_t$ (W/m²)', 'ct1n'),
    (df_matriz_meas['GTI_AVG_TOTAL'], r'$AVG_t$ (W/m²)', 'avg'),
]

y_lcim = gti_lcim.squeeze(
)  # por si modelar_gti devuelve un DataFrame de 1 columna

# rango común (mismos límites en ambos ejes por aspect='equal' + sharey)
vals = pd.concat([d[0] for d in datos] + [y_lcim])
lo, hi = float(vals.min()), float(vals.max())
diag = np.linspace(lo, hi, 100)

if plot:
    fig, axes = plt.subplots(1,
                             2,
                             figsize=(3.5, 1.9),
                             constrained_layout=True,
                             sharey=True)

    hbs = []
    for ax, (xraw, xlabel, tag) in zip(axes, datos):
        # alinear medida y LCIM por índice y sacar NaN: hexbin NO alinea solo
        par = pd.DataFrame({'x': xraw, 'y': y_lcim}).dropna()
        hb = ax.hexbin(par['x'],
                       par['y'],
                       gridsize=50,
                       cmap='magma_r',
                       mincnt=1,
                       extent=(lo, hi, lo, hi))
        ax.plot(diag, diag, 'k--', linewidth=0.8)
        ax.set_aspect('equal')
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(xlabel)
        ax.grid(True, alpha=0.4, linewidth=0.5)

        hbs.append(hb)

    # misma escala de color en ambos paneles -> una sola norma compartida
    vmax = max(hb.get_array().max() for hb in hbs)
    for hb in hbs:
        hb.set_norm(LogNorm(vmin=1, vmax=vmax))

    axes[0].set_ylabel(r'$LCIM_t$ (W/m²)')
    fig.colorbar(hbs[-1], ax=axes, shrink=0.8, label='Counts')
    # fig.savefig('gti_ct1n_avg_vs_lcim.pdf')
    plt.show()

    import matplotlib.dates as mdates

    fig, ax = plt.subplots(figsize=(3.5, 2.2), constrained_layout=True)

    ax.plot(gti_lcim, label=r'$LCIM_t$', linewidth=0.9, color='k', zorder=5)
    ax.plot(df_matriz_meas['GTI_CT1_NORTE'],
            label=r'$EM1N_t$',
            linewidth=0.7,
            alpha=0.8)
    ax.plot(df_matriz_meas['GTI_CT1_SUR'],
            label=r'$EM1S_t$',
            linewidth=0.7,
            alpha=0.8)
    ax.plot(df_matriz_meas['GTI_CT2_NORTE'],
            label=r'$EM2N_t$',
            linewidth=0.7,
            alpha=0.8)
    ax.plot(df_matriz_meas['GTI_CT2_SUR'],
            label=r'$EM2S_t$',
            linewidth=0.7,
            alpha=0.8)
    ax.plot(df_matriz_meas['GTI_AVG_TOTAL'],
            label=r'$AVG_t$',
            linewidth=0.7,
            color='r')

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

    # fig.savefig('gti_timeseries.pdf')
    plt.show()
