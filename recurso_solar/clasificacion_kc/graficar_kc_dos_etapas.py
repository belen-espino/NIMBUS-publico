import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from config import LATdeg, LONdeg
from pvlib import solarposition
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

# ============================================================
# Carga y preparación de datos (igual que antes)
# ============================================================
RUTA_MEAS = rutas.DATOS_PROCESADOS
matriz_kc = pd.read_csv(RUTA_MEAS / 'matriz_kc_modelo_ghi_v2.csv', index_col=0)
matriz_kc.index = pd.to_datetime(matriz_kc.index)
fecha_lim = '2023-12'
shift = 2
mask = matriz_kc.index < fecha_lim
# matriz_kc.loc[mask] = matriz_kc.loc[mask].shift(shift)
cols = ['KC_CT1_NORTE', 'KC_CT1_SUR', 'KC_CT2_NORTE', 'KC_CT2_SUR']
matriz_kc = matriz_kc[cols]

## Filtro altura solar > 10°
tz = 'America/Montevideo'  # <-- ajustar si corresponde
idx_tz = matriz_kc.index
if idx_tz.tz is None:
    idx_tz = idx_tz.tz_localize(tz)

solpos = solarposition.get_solarposition(idx_tz, LATdeg, LONdeg)
altura_solar = solpos['apparent_elevation']  # grados
altura_solar.index = matriz_kc.index
mask_sol = altura_solar > 10
matriz_kc = matriz_kc[mask_sol]

# --- DIAGNOSTICO 1: chequear que el filtro de altura solar no haya vaciado todo ---
print('=== DIAGNOSTICO 1: filtro de altura solar ===')
print(f'Filas totales tras filtro solar: {len(matriz_kc)}')
print(f'NaNs por columna tras filtro solar:\n{matriz_kc.isna().sum()}')
if len(matriz_kc) > 0:
    print(
        f'Rango de fechas: {matriz_kc.index.min()} a {matriz_kc.index.max()}')

# Agrupamos por hora
grupo_hora = matriz_kc.groupby(matriz_kc.index.floor('h'))
kc_hora_mean = grupo_hora.mean()  # index: timestamp horario, cols: 4 lugares
kc_hora_std = grupo_hora.std()  # std intra-hora (temporal), por lugar
kc_hora_count = grupo_hora.count(
)  # cantidad de muestras 5-min que aportaron a cada hora

# --- Filtro de completitud: descartamos horas con muchos datos faltantes ---
# El dato es 5-minutal, entonces una hora completa tiene ~12 muestras (menos en los
# bordes de la ventana de sol, donde el filtro de altura solar puede recortar algunas).
# Exigimos que las 4 columnas tengan al menos MIN_FRACCION_COMPLETA de las muestras
# esperadas en esa hora, para no clasificar (ni usar como validacion) horas mayormente vacias.
MUESTRAS_ESPERADAS_HORA = 12
MIN_FRACCION_COMPLETA = 0.7
min_muestras_requeridas = MUESTRAS_ESPERADAS_HORA * MIN_FRACCION_COMPLETA

horas_completas = kc_hora_count.index[(kc_hora_count
                                       >= min_muestras_requeridas).all(axis=1)]

print(
    f'Horas totales (con al menos 1 muestra tras filtro solar): {len(kc_hora_mean)}'
)
print(
    f'Horas completas (>= {MIN_FRACCION_COMPLETA:.0%} de datos en las 4 columnas): {len(horas_completas)}'
)

kc_hora_mean = kc_hora_mean.loc[horas_completas]
kc_hora_std = kc_hora_std.loc[horas_completas]

# --- DIAGNOSTICO 2: chequear el filtro de completitud ---
print('\n=== DIAGNOSTICO 2: filtro de completitud ===')
print(f'kc_hora_count (primeras filas):\n{kc_hora_count.head()}')
print(f'Distribucion de conteos minimos por hora (min entre las 4 columnas):')
print(kc_hora_count.min(axis=1).value_counts().sort_index())
print(f'horas_completas: {len(horas_completas)}')
print(f'kc_hora_mean tras filtro (shape): {kc_hora_mean.shape}')
print(f'NaNs en kc_hora_mean tras filtro:\n{kc_hora_mean.isna().sum()}')

# Desv estandar ENTRE las 4 series, en esa hora (variabilidad ESPACIAL)
std_entre_series = kc_hora_mean.std(
    axis=1)  # una sola serie, index=timestamp horario

df_horas = pd.DataFrame({'std_espacial': std_entre_series}).dropna()

# ============================================================
# ETAPA 1: separar horas de alta variabilidad espacial
# ============================================================
# Miramos el histograma de std_espacial para elegir el umbral (percentil 95 como punto de partida)
fig_hist, ax_hist = plt.subplots(figsize=(8, 5))
ax_hist.hist(df_horas['std_espacial'], bins=80, color='steelblue', alpha=0.8)

PERCENTIL_UMBRAL = 95
umbral_std_espacial = df_horas['std_espacial'].quantile(PERCENTIL_UMBRAL / 100)
UMBRAL_STD_ESPACIAL = 0.050  # Pruebo imponiendo el umbral en vez del percentil
umbral_std_espacial = UMBRAL_STD_ESPACIAL

ax_hist.axvline(
    umbral_std_espacial,
    color='red',
    linestyle='--',
    label=f'Percentil {PERCENTIL_UMBRAL}: {umbral_std_espacial:.3f}')
ax_hist.set_xlabel(
    'Desv. std entre las 4 series (variabilidad espacial, por hora)')
ax_hist.set_ylabel('Cantidad de horas')
ax_hist.set_title('Histograma de variabilidad espacial (std entre lugares)')
ax_hist.legend()
ax_hist.grid(alpha=0.3)
plt.show()

# print(
#     f'Umbral de variabilidad espacial (percentil {PERCENTIL_UMBRAL}): {umbral_std_espacial:.4f}'
# )
print(
    f'Umbral de variabilidad espacial (valor fijo): {umbral_std_espacial:.4f}')

# Grupo 1: alta variabilidad espacial (por encima del umbral)
horas_alta_var_espacial = df_horas.index[df_horas['std_espacial'] >
                                         umbral_std_espacial]
horas_resto = df_horas.index[df_horas['std_espacial'] <= umbral_std_espacial]

print(f'Horas con alta variabilidad espacial: {len(horas_alta_var_espacial)} '
      f'({len(horas_alta_var_espacial) / len(df_horas):.1%} del total)')
print(f'Horas restantes (para clusterizar en etapa 2): {len(horas_resto)}')

# ============================================================
# ETAPA 2: clusterizar el RESTO en 3 grupos (Kc medio, Kc std intra-hora)
# NOTA: no incluimos std_espacial aca, porque ya la separamos en la etapa 1
# y su escala mucho menor dominaba/distorsionaba la clusterizacion (por eso
# el tutor sugirio el enfoque en dos etapas).
# ============================================================

# Armamos el dataframe apilado SOLO con las horas del "resto" (baja var. espacial)
# una fila por (hora, lugar)
filas = []
for col in cols:
    tmp = pd.DataFrame({
        'timestamp': kc_hora_mean.index,
        'lugar': col,
        'kc_mean': kc_hora_mean[col].values,
        'kc_std': kc_hora_std[col].values,
    })
    filas.append(tmp)

df_stack = pd.concat(filas, ignore_index=True)
df_stack = df_stack.dropna(subset=['kc_mean', 'kc_std'])

# Filtramos: nos quedamos solo con las horas de baja variabilidad espacial
df_stack_resto = df_stack[df_stack['timestamp'].isin(horas_resto)].copy()
df_stack_alta_var = df_stack[df_stack['timestamp'].isin(
    horas_alta_var_espacial)].copy()

# Normalizacion z-score, SOLO con kc_mean y kc_std
feature_cols = ['kc_mean', 'kc_std']
scaler = StandardScaler()
X = scaler.fit_transform(df_stack_resto[feature_cols])

N_CLUSTERS = 3
gmm = GaussianMixture(n_components=N_CLUSTERS, random_state=42, n_init=10)
df_stack_resto['cluster_gmm'] = gmm.fit_predict(X)

# Interpretamos los clusters automaticamente segun su kc_mean promedio:
# mayor kc_mean -> cielo claro; menor kc_mean -> cubierto; el restante -> variable
resumen = df_stack_resto.groupby('cluster_gmm')[feature_cols].agg(
    ['mean', 'std', 'count'])
print(
    '\nResumen por cluster (etapa 2, sobre horas de baja variabilidad espacial):'
)
print(resumen)

orden_por_kc = resumen[('kc_mean', 'mean')].sort_values()
idx_cubierto = orden_por_kc.index[0]
idx_claro = orden_por_kc.index[-1]
idx_variable = [
    i for i in orden_por_kc.index if i not in (idx_cubierto, idx_claro)
][0]

mapa_etiquetas = {
    idx_claro: 'cielo_claro',
    idx_cubierto: 'cielo_cubierto',
    idx_variable: 'nubosidad_variable',
}
df_stack_resto['categoria'] = df_stack_resto['cluster_gmm'].map(mapa_etiquetas)

print('\nMapeo cluster -> categoria (segun kc_mean promedio, mayor a menor):')
for idx_c, etiqueta in mapa_etiquetas.items():
    print(
        f'  cluster {idx_c} -> {etiqueta} (kc_mean={resumen.loc[idx_c, ("kc_mean", "mean")]:.3f})'
    )

# Etiquetamos el grupo de alta variabilidad espacial (separado en etapa 1)
df_stack_alta_var['categoria'] = 'alta_variabilidad_espacial'

# Unimos todo en un solo dataframe final con las 4 categorias
df_final = pd.concat([df_stack_resto, df_stack_alta_var], ignore_index=True)

print('\nCantidad de horas-lugar por categoria final:')
print(df_final['categoria'].value_counts())

# ============================================================
# Grafico final: kc_mean vs kc_std, coloreado por categoria (4 grupos), un panel por lugar
# ============================================================
categorias_orden = [
    'cielo_claro', 'cielo_cubierto', 'nubosidad_variable',
    'alta_variabilidad_espacial'
]
colores_categoria = {
    'cielo_claro': 'gold',
    'cielo_cubierto': 'steelblue',
    'nubosidad_variable': 'seagreen',
    'alta_variabilidad_espacial': 'crimson',
}

fig2, axes2 = plt.subplots(2, 2, figsize=(16, 10), sharex=True, sharey=True)
axes2 = axes2.flatten()

for ax, col in zip(axes2, cols):
    sub = df_final[df_final['lugar'] == col]
    for cat in categorias_orden:
        sub_c = sub[sub['categoria'] == cat]
        ax.scatter(
            sub_c['kc_mean'],
            sub_c['kc_std'],
            s=15,
            alpha=0.6,
            color=colores_categoria[cat],
            label=cat if col == cols[0] else None,
        )
    ax.set_title(col)
    ax.set_xlabel('Kc promedio por hora')
    ax.set_ylabel('Desv. std Kc (dentro de la hora)')
    ax.grid(alpha=0.3)

fig2.legend(loc='center left', bbox_to_anchor=(0.83, 0.85))
plt.subplots_adjust(
    right=0.82)  # deja espacio a la derecha para que la leyenda no se corte
plt.suptitle(
    f'Clasificación en dos etapas: variabilidad espacial (umbral={umbral_std_espacial:.3f}) '
    f'+ GMM k=3 sobre el resto (Kc_mean, Kc_std)')
plt.tight_layout()
plt.show()

# df_final queda disponible con columnas: timestamp, lugar, kc_mean, kc_std, categoria
# util para el siguiente paso (revisar dias representativos de cada categoria)

# ============================================================
# Grafica: kc_mean vs kc_std, coloreado por categoria (3 grupos), un panel por lugar
# ============================================================
categorias_orden = ['cielo_claro', 'cielo_cubierto', 'nubosidad_variable']
colores_categoria = {
    'cielo_claro': 'gold',
    'cielo_cubierto': 'steelblue',
    'nubosidad_variable': 'seagreen',
}

fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
axes2 = axes2.flatten()

for ax, col in zip(axes2, cols):
    sub = df_stack_resto[df_stack_resto['lugar'] == col]
    for cat in categorias_orden:
        sub_c = sub[sub['categoria'] == cat]
        ax.scatter(
            sub_c['kc_mean'],
            sub_c['kc_std'],
            s=15,
            alpha=0.6,
            color=colores_categoria[cat],
            label=cat if col == cols[0] else None,
        )
    ax.set_title(col)
    ax.set_xlabel('Kc promedio por hora')
    ax.set_ylabel('Desv. std Kc (dentro de la hora)')
    ax.grid(alpha=0.3)

fig2.legend(loc='center left', bbox_to_anchor=(0.83, 0.85))
plt.subplots_adjust(
    right=0.82)  # deja espacio a la derecha para que la leyenda no se corte
plt.tight_layout()
plt.show()

# ============================================================
# Validación visual: HORAS representativas de cada categoría
# (la clasificación es por hora-lugar, no por día -> validamos a ese nivel)
# ============================================================

# --- Distancia al centroide (para cielo_claro / cielo_cubierto / nubosidad_variable) ---
centroides = gmm.means_  # shape (N_CLUSTERS, 2) en espacio escalado, mismo orden que X
dist_centroide = np.linalg.norm(
    X - centroides[df_stack_resto['cluster_gmm'].values], axis=1)
df_stack_resto = df_stack_resto.copy()
df_stack_resto['dist_centroide'] = dist_centroide

# --- Para alta_variabilidad_espacial: distancia a la MEDIANA del std_espacial del grupo ---
df_stack_alta_var = df_stack_alta_var.copy()
tmp_alta = df_stack_alta_var.merge(df_horas['std_espacial'],
                                   left_on='timestamp',
                                   right_index=True)
mediana_std_esp = tmp_alta['std_espacial'].median()
tmp_alta['dist_centroide'] = (tmp_alta['std_espacial'] - mediana_std_esp).abs()

# --- Completitud de la ventana de contexto (3h: 1h antes + la hora + 1h despues) ---
VENTANA_CONTEXTO = pd.Timedelta(hours=1)
MUESTRAS_ESPERADAS_VENTANA = MUESTRAS_ESPERADAS_HORA * 3  # 3 horas
MIN_FRACCION_VENTANA = 0.8  # mas exigente que para clasificar, porque es para *mostrar*


def completitud_ventana(ts, lugar):
    """Cuenta cuantas muestras 5-min hay disponibles (no NaN) en la ventana de 3h para ese lugar."""
    ts = pd.Timestamp(ts)
    ventana_ini = ts - VENTANA_CONTEXTO
    ventana_fin = ts + pd.Timedelta(hours=1) + VENTANA_CONTEXTO
    datos = matriz_kc.loc[ventana_ini:ventana_fin, lugar]
    return datos.notna().sum()


def elegir_representativas(candidatos_ordenados, n_deseadas):
    """Recorre candidatos ya ordenados por 'representatividad' y se queda con los
    primeros n_deseadas que ademas tengan una ventana de contexto suficientemente completa."""
    elegidas = []
    for _, fila in candidatos_ordenados.iterrows():
        n_muestras = completitud_ventana(fila['timestamp'], fila['lugar'])
        if n_muestras >= MUESTRAS_ESPERADAS_VENTANA * MIN_FRACCION_VENTANA:
            elegidas.append((fila['timestamp'], fila['lugar']))
        if len(elegidas) >= n_deseadas:
            break
    return elegidas


N_HORAS_POR_CATEGORIA = 4
filas_representativas = {}

for cat in ['cielo_claro', 'cielo_cubierto', 'nubosidad_variable']:
    candidatos = df_stack_resto[df_stack_resto['categoria'] ==
                                cat].sort_values('dist_centroide')
    filas_representativas[cat] = elegir_representativas(
        candidatos, N_HORAS_POR_CATEGORIA)

candidatos_alta_var = tmp_alta.sort_values('dist_centroide')
filas_representativas['alta_variabilidad_espacial'] = elegir_representativas(
    candidatos_alta_var, N_HORAS_POR_CATEGORIA)

for cat, muestras in filas_representativas.items():
    print(
        f'\nHoras representativas elegidas para "{cat}" (con ventana de contexto >= '
        f'{MIN_FRACCION_VENTANA:.0%} completa):')
    for ts, lugar in muestras:
        print(f'  {ts} - {lugar}')

# --- Graficamos cada hora representativa con contexto (1h antes, 1h despues) ---
for cat in categorias_orden:
    muestras = filas_representativas[cat]
    if len(muestras) == 0:
        print(
            f'\n(!) No se encontraron horas representativas de "{cat}" con ventana completa; '
            f'considera bajar MIN_FRACCION_VENTANA.')
        continue

    fig_horas, axes_horas = plt.subplots(len(muestras),
                                         1,
                                         figsize=(10, 3 * len(muestras)),
                                         sharey=True,
                                         squeeze=False)
    axes_horas = axes_horas.flatten()

    for ax, (ts, lugar_foco) in zip(axes_horas, muestras):
        ts = pd.Timestamp(ts)
        ventana_ini = ts - VENTANA_CONTEXTO
        ventana_fin = ts + pd.Timedelta(hours=1) + VENTANA_CONTEXTO
        datos_ventana = matriz_kc.loc[ventana_ini:ventana_fin]

        for col in cols:
            estilo = dict(linewidth=1.6,
                          alpha=0.9) if col == lugar_foco else dict(
                              linewidth=0.8, alpha=0.4)
            ax.plot(datos_ventana.index,
                    datos_ventana[col],
                    marker='.',
                    markersize=3,
                    label=col,
                    **estilo)

        # sombreado de la hora exacta que se clasifico
        ax.axvspan(ts, ts + pd.Timedelta(hours=1), color='orange', alpha=0.15)
        ax.axhline(1.0, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
        ax.set_xlim(
            ventana_ini, ventana_fin
        )  # fija la ventana completa, no depende de que datos existan
        ax.set_title(f'{ts:%Y-%m-%d %H:%M} — lugar: {lugar_foco}')
        ax.set_ylabel('Kc (5 min)')
        ax.grid(alpha=0.3)

    axes_horas[-1].set_xlabel('Hora')
    axes_horas[0].legend(loc='upper right', fontsize=8)
    plt.suptitle(
        f'Horas representativas — categoría: {cat}\n'
        f'(línea gruesa = lugar clasificado; sombreado = hora evaluada; líneas finas = otros lugares como contexto)'
    )
    plt.tight_layout()
    plt.show()
