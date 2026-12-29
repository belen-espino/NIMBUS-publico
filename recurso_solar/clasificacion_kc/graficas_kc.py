import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os

from config import LATdeg, LONdeg
from pvlib import solarposition

RUTA_MEAS = rutas.DATOS_PROCESADOS
matriz_kc = pd.read_csv(RUTA_MEAS / 'matriz_kc_v4.csv', index_col=0)
matriz_kc.index = pd.to_datetime(matriz_kc.index)

cols = ['KC_CT1_NORTE', 'KC_CT1_SUR', 'KC_CT2_NORTE', 'KC_CT2_SUR']
matriz_kc = matriz_kc[cols]

## Filtro altura solar < 10°

tz = 'America/Montevideo'  # <-- ajustar si corresponde
idx_tz = matriz_kc.index
if idx_tz.tz is None:
    idx_tz = idx_tz.tz_localize(tz)

solpos = solarposition.get_solarposition(idx_tz, LATdeg, LONdeg)
altura_solar = solpos['apparent_elevation']  # grados
altura_solar.index = matriz_kc.index  # volvemos a index sin tz para alinear

mask_sol = altura_solar > 10
matriz_kc = matriz_kc[mask_sol]

# Agrupamos por marca temporal horaria (floor a la hora)
grupo_hora = matriz_kc.groupby(matriz_kc.index.floor('h'))

# Promedio de Kc por hora, para cada columna
kc_hora_mean = grupo_hora.mean()  # index: timestamp horario, cols: 4 lugares
# Desv estandar de Kc dentro de esa hora (5-minutal), para cada columna
kc_hora_std = grupo_hora.std()

# Graficamos: scatter coloreado por std_entre_series, con limites de color acotados
# (percentiles, para que el rango no lo dominen los pocos outliers altos)
std_entre_series_full = kc_hora_mean.std(axis=1)
vmin, vmax = std_entre_series_full.quantile([0.02, 0.90])

fig0, axes0 = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
axes0 = axes0.flatten()

for ax, col in zip(axes0, cols):
    x = kc_hora_mean[col]
    y = kc_hora_std[col]
    c = std_entre_series_full

    sc0 = ax.scatter(x,
                     y,
                     c=c,
                     cmap='viridis',
                     s=15,
                     alpha=0.8,
                     vmin=vmin,
                     vmax=vmax)
    ax.set_title(col)
    ax.set_xlabel('Kc promedio por hora')
    ax.set_ylabel('Desv. std Kc (dentro de la hora)')
    ax.grid(alpha=0.3)

fig0.colorbar(sc0,
              ax=axes0,
              label='Desv. std entre las 4 series (misma hora)',
              shrink=0.8)
plt.suptitle(
    'Kc promedio por hora vs Desv. estándar intra-hora, coloreado por dispersión entre lugares\n'
    f'(color acotado a percentiles 2-90: {vmin:.3f} - {vmax:.3f})')
plt.show()

# Graficamos: una figura con 4 subplots (uno por columna), densidad en vez de scatter
fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
axes = axes.flatten()

for ax, col in zip(axes, cols):
    x = kc_hora_mean[col]
    y = kc_hora_std[col]

    hb = ax.hexbin(
        x,
        y,
        gridsize=60,
        cmap='viridis',
        mincnt=1,
        norm=mcolors.LogNorm(
        ),  # escala log: resalta zonas de baja densidad tambien
    )
    ax.set_title(col)
    ax.set_xlabel('Kc promedio por hora')
    ax.set_ylabel('Desv. std Kc (dentro de la hora)')
    ax.grid(alpha=0.3)

# Colorbar compartida (cuenta de puntos por hexágono, escala log)
fig.colorbar(hb, ax=axes, label='Cantidad de horas (escala log)', shrink=0.8)

plt.suptitle(
    'Kc promedio por hora vs Desv. estándar intra-hora — densidad de puntos')
plt.show()

# ============================================================
# Clustering (GMM) sobre Kc_mean, Kc_std, std_entre_series
# Opción A: "stack" -> cada hora aporta 4 filas (una por columna/lugar)
# ============================================================
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

# Desv estandar ENTRE las 4 series, en esa hora (usamos el promedio horario de cada columna)
std_entre_series = kc_hora_mean.std(axis=1)

# Armamos el dataframe apilado: una fila por (hora, lugar)
filas = []
for col in cols:
    tmp = pd.DataFrame({
        'timestamp': kc_hora_mean.index,
        'lugar': col,
        'kc_mean': kc_hora_mean[col].values,
        'kc_std': kc_hora_std[col].values,
        'std_entre_series': std_entre_series.values,
    })
    filas.append(tmp)

df_stack = pd.concat(filas, ignore_index=True)
df_stack = df_stack.dropna(subset=['kc_mean', 'kc_std', 'std_entre_series'])

# Normalizacion z-score
feature_cols = ['kc_mean', 'kc_std', 'std_entre_series']
scaler = StandardScaler()
X = scaler.fit_transform(df_stack[feature_cols])

# Probamos varios k y evaluamos DOS criterios:
# 1) BIC (ajuste estadistico puro)
# 2) Compacidad del cluster de "cielo claro" (candidato = cluster con mayor kc_mean promedio)
#    porque el objetivo es que cielo claro quede bien aislado y compacto,
#    no solo que el BIC sea minimo.
resultados = {}
for k in [3, 4, 5]:
    gmm_k = GaussianMixture(n_components=k, random_state=42, n_init=10)
    labels_k = gmm_k.fit_predict(X)
    bic_k = gmm_k.bic(X)

    tmp = df_stack.copy()
    tmp['cluster'] = labels_k
    stats_k = tmp.groupby('cluster')[feature_cols].agg(
        ['mean', 'std', 'count'])

    # Candidato a "cielo claro": cluster con mayor kc_mean promedio
    cluster_claro = stats_k[('kc_mean', 'mean')].idxmax()
    kc_mean_claro = stats_k.loc[cluster_claro, ('kc_mean', 'mean')]
    kc_std_interno_claro = stats_k.loc[cluster_claro, (
        'kc_mean', 'std')]  # dispersion DENTRO del cluster
    n_claro = stats_k.loc[cluster_claro, ('kc_mean', 'count')]

    resultados[k] = {
        'bic': bic_k,
        'cluster_claro_idx': cluster_claro,
        'kc_mean_claro': kc_mean_claro,
        'dispersion_interna_claro':
        kc_std_interno_claro,  # MENOR = mas compacto = mejor
        'n_claro': n_claro,
        'labels': labels_k,
        'gmm': gmm_k,
    }
    print(
        f"k={k} | BIC={bic_k:.1f} | cluster 'cielo claro'=idx {cluster_claro} "
        f"(kc_mean={kc_mean_claro:.3f}, dispersion interna={kc_std_interno_claro:.3f}, n={n_claro})"
    )

# Eleccion final: priorizamos que el cluster de cielo claro sea compacto (dispersion interna baja)
# y de tamano razonable, no solo el menor BIC. Ajustar manualmente si el criterio automatico no convence.
N_CLUSTERS = min(resultados,
                 key=lambda k: resultados[k]['dispersion_interna_claro'])
print(
    f"\n-> k elegido por compacidad del cluster de cielo claro: {N_CLUSTERS}")
print(
    "   (si preferis forzar un valor especifico, seteá N_CLUSTERS manualmente)"
)

gmm = resultados[N_CLUSTERS]['gmm']
df_stack['cluster'] = resultados[N_CLUSTERS]['labels']

# Chequeo rapido de cohesion del cluster de "cielo claro":
# el cluster con mayor kc_mean promedio y menor kc_std promedio deberia ser
# el mas compacto (baja std interna en sus propias features)
resumen_clusters = df_stack.groupby('cluster')[feature_cols].agg(
    ['mean', 'std', 'count'])
print('\nResumen por cluster (media, std, cantidad de puntos):')
print(resumen_clusters)

# Grafico 2D (kc_mean vs kc_std) coloreado por cluster, un panel por lugar
fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
axes2 = axes2.flatten()

colores_cluster = plt.cm.tab10.colors  # paleta discreta

for ax, col in zip(axes2, cols):
    sub = df_stack[df_stack['lugar'] == col]
    for k in range(N_CLUSTERS):
        sub_k = sub[sub['cluster'] == k]
        ax.scatter(
            sub_k['kc_mean'],
            sub_k['kc_std'],
            s=15,
            alpha=0.6,
            color=colores_cluster[k],
            label=f'Cluster {k}' if col == cols[0] else None,
        )
    ax.set_title(col)
    ax.set_xlabel('Kc promedio por hora')
    ax.set_ylabel('Desv. std Kc (dentro de la hora)')
    ax.grid(alpha=0.3)

fig2.legend(loc='center left', bbox_to_anchor=(0.92, 0.5))
plt.suptitle(
    f'Clustering GMM (k={N_CLUSTERS}) sobre Kc_mean, Kc_std, std_entre_series (z-score)'
)
plt.show()
