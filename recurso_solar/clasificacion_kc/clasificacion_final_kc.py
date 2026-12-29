import sys
from pathlib import Path

sys.path.insert(0,
                str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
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
# Carga y preparación de datos
# ============================================================
RUTA_MEAS = rutas.DATOS_PROCESADOS
RUTA_SALIDA = RUTA_MEAS / 'clasificacion_horaria_kc.csv'
# Opcional: CSV auxiliar con el detalle de las horas Caso B, por si despues hay
# que justificar/revisar una hora puntual (no es necesario para el analisis de PR)
RUTA_SALIDA_DETALLE = RUTA_MEAS / 'clasificacion_horaria_kc_detalle_caso_b.csv'
DIR_FIGURA = rutas.IMAGENES / 'clasificacion_cielo'
RUTA_FIGURA = DIR_FIGURA / 'clasificacion_kc.png'

matriz_kc = pd.read_csv(RUTA_MEAS / 'matriz_kc_modelo_ghi_v2.csv', index_col=0)
matriz_kc.index = pd.to_datetime(matriz_kc.index)

cols = ['KC_CT1_NORTE', 'KC_CT1_SUR', 'KC_CT2_NORTE', 'KC_CT2_SUR']
matriz_kc = matriz_kc[cols]

## Filtro altura solar > 10°
tz = 'America/Montevideo'  # <-- ajustar si corresponde
idx_tz = matriz_kc.index
if idx_tz.tz is None:
    idx_tz = idx_tz.tz_localize(tz)

solpos = solarposition.get_solarposition(idx_tz, LATdeg, LONdeg)
altura_solar = solpos['apparent_elevation']
altura_solar.index = matriz_kc.index
mask_sol = altura_solar > 10
matriz_kc = matriz_kc[mask_sol]

# Agrupamos por hora
grupo_hora = matriz_kc.groupby(matriz_kc.index.floor('h'))
kc_hora_mean = grupo_hora.mean()
kc_hora_std = grupo_hora.std()
kc_hora_count = grupo_hora.count()

# --- Filtro de completitud (cadencia inferida automaticamente) ---
diffs = matriz_kc.index.to_series().diff().dropna()
cadencia = diffs.mode()[0]
MUESTRAS_ESPERADAS_HORA = int(pd.Timedelta(hours=1) / cadencia)
print(
    f'Cadencia detectada: {cadencia} -> {MUESTRAS_ESPERADAS_HORA} muestras esperadas por hora'
)

MIN_FRACCION_COMPLETA = 0.7
min_muestras_requeridas = MUESTRAS_ESPERADAS_HORA * MIN_FRACCION_COMPLETA
horas_completas = kc_hora_count.index[(kc_hora_count
                                       >= min_muestras_requeridas).all(axis=1)]

print(
    f'Horas totales: {len(kc_hora_mean)} | Horas completas: {len(horas_completas)}'
)

kc_hora_mean = kc_hora_mean.loc[horas_completas]
kc_hora_std = kc_hora_std.loc[horas_completas]

# Desv estandar ENTRE las 4 series, en esa hora (variabilidad ESPACIAL)
std_entre_series = kc_hora_mean.std(axis=1)
df_horas = pd.DataFrame({'std_espacial': std_entre_series}).dropna()

# ============================================================
# ETAPA 1: separar horas de alta variabilidad espacial (Caso A)
# Umbral fijo, segun lo acordado con el tutor (no percentil)
# ============================================================
UMBRAL_STD_ESPACIAL = 0.050
umbral_std_espacial = UMBRAL_STD_ESPACIAL

horas_alta_var_espacial = df_horas.index[df_horas['std_espacial'] >
                                         umbral_std_espacial]
horas_resto = df_horas.index[df_horas['std_espacial'] <= umbral_std_espacial]

print(
    f'\nUmbral de variabilidad espacial (valor fijo): {umbral_std_espacial:.4f}'
)
print(
    f'Caso A (alta variabilidad espacial, por construcción): {len(horas_alta_var_espacial)} horas '
    f'({len(horas_alta_var_espacial) / len(df_horas):.1%})')
print(f'Resto (candidatas a Etapa 2): {len(horas_resto)} horas')

# ============================================================
# ETAPA 2: clusterizar el RESTO en 3 grupos (Kc_mean, Kc_std), por hora-lugar
# ============================================================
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

df_stack_resto = df_stack[df_stack['timestamp'].isin(horas_resto)].copy()

feature_cols = ['kc_mean', 'kc_std']
scaler = StandardScaler()
X = scaler.fit_transform(df_stack_resto[feature_cols])

N_CLUSTERS = 3
gmm = GaussianMixture(n_components=N_CLUSTERS, random_state=42, n_init=10)
df_stack_resto['cluster_gmm'] = gmm.fit_predict(X)

resumen = df_stack_resto.groupby('cluster_gmm')[feature_cols].agg(
    ['mean', 'std', 'count'])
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

print('\nMapeo cluster -> categoria:')
for idx_c, etiqueta in mapa_etiquetas.items():
    print(
        f'  cluster {idx_c} -> {etiqueta} (kc_mean={resumen.loc[idx_c, ("kc_mean", "mean")]:.3f})'
    )

# ============================================================
# IDENTIFICACIÓN DEL CASO B (secciones en desacuerdo, fuera del umbral espacial)
# ============================================================
pivot_categorias = df_stack_resto.pivot(index='timestamp',
                                        columns='lugar',
                                        values='categoria')
pivot_categorias = pivot_categorias[cols]

n_categorias_distintas = pivot_categorias.nunique(axis=1)
horas_consistentes = n_categorias_distintas[n_categorias_distintas == 1].index
horas_caso_B = n_categorias_distintas[n_categorias_distintas > 1].index

print(
    f'\nHoras consistentes: {len(horas_consistentes)} | Horas Caso B: {len(horas_caso_B)}'
)


def analizar_discrepancia(fila):
    conteo = fila.value_counts()
    mayoria = conteo.index[0]
    n_mayoria = conteo.iloc[0]
    discrepantes = fila[fila != mayoria].index.tolist()
    return pd.Series({
        'categoria_mayoritaria':
        mayoria if n_mayoria > 2 else 'empate',
        'lugares_discrepantes':
        ','.join(discrepantes) if n_mayoria > 2 else 'empate_sin_mayoria',
        'tipo_split':
        f'{n_mayoria}-{4 - n_mayoria}' if n_mayoria > 2 else '2-2',
    })


df_caso_B = pivot_categorias.loc[horas_caso_B].apply(analizar_discrepancia,
                                                     axis=1)

# ============================================================
# RECLASIFICACIÓN DEL CASO B
# Regla acordada:
#   - Split 3-1 con lugar discrepante = CT1_SUR o CT2_SUR, Y dentro de la ventana
#     horaria donde se detectó el sesgo sistemático -> 'excluido_sesgo_sensor'
#   - Todo lo demas del Caso B (splits 3-1 con NORTE discrepante, o fuera de la
#     ventana horaria, o empates 2-2 sin un sensor culpable claro) -> 'alta_variabilidad_espacial'
# ============================================================
SENSORES_SOSPECHOSOS = {'KC_CT1_SUR', 'KC_CT2_SUR'}
VENTANA_HORAS_SOSPECHOSAS = {7, 8, 16, 17,
                             18}  # segun los boxplots de sesgo por hora


def reclasificar_caso_b(ts, fila):
    hora = pd.Timestamp(ts).hour
    if fila['tipo_split'] == '2-2':
        return 'alta_variabilidad_espacial'  # sin un sensor culpable claro
    lugares_disc = set(fila['lugares_discrepantes'].split(','))
    if lugares_disc & SENSORES_SOSPECHOSOS and hora in VENTANA_HORAS_SOSPECHOSAS:
        return 'excluido_sesgo_sensor'
    return 'alta_variabilidad_espacial'


df_caso_B['categoria_final'] = [
    reclasificar_caso_b(ts, fila) for ts, fila in df_caso_B.iterrows()
]

print('\nResultado de la reclasificación del Caso B:')
print(df_caso_B['categoria_final'].value_counts())

# ============================================================
# ARMADO DEL RESULTADO FINAL: una categoria por hora
# ============================================================
categoria_por_hora = pd.Series(index=horas_completas, dtype=object)

# Caso A (alta variabilidad espacial "por construcción")
categoria_por_hora.loc[horas_alta_var_espacial] = 'alta_variabilidad_espacial'

# Horas consistentes: la categoria es la misma en las 4 columnas -> tomamos cualquiera
categoria_por_hora.loc[horas_consistentes] = pivot_categorias.loc[
    horas_consistentes].iloc[:, 0]

# Horas de Caso B: la categoria final que acabamos de decidir
categoria_por_hora.loc[df_caso_B.index] = df_caso_B['categoria_final']

print('\nDistribución final de categorías (todas las horas):')
print(categoria_por_hora.value_counts())
print(
    f'\nHoras sin categoria asignada (no deberian existir): {categoria_por_hora.isna().sum()}'
)

# ============================================================
# GUARDADO DEL CSV FINAL
# ============================================================
df_export = categoria_por_hora.rename('categoria').rename_axis(
    'timestamp').reset_index()
df_export = df_export.sort_values('timestamp')

# df_export.to_csv(RUTA_SALIDA, index=False)
print(f'\nGuardado: {RUTA_SALIDA}')

# df_caso_B.join(df_horas).to_csv(RUTA_SALIDA_DETALLE)
print(f'Guardado (detalle Caso B): {RUTA_SALIDA_DETALLE}')

plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
})

# Un punto por hora: promedio entre los 4 sensores de Kc_mean y Kc_std
mean_kc_planta = kc_hora_mean.mean(axis=1)
std_kc_planta = kc_hora_std.mean(axis=1)

ORDEN_CATEGORIAS = [
    'cielo_claro', 'cielo_cubierto', 'nubosidad_variable',
    'alta_variabilidad_espacial'
]
colores_categoria = {
    'cielo_claro': 'gold',
    'cielo_cubierto': 'steelblue',
    'nubosidad_variable': 'seagreen',
    'alta_variabilidad_espacial': 'crimson',
}

fig, ax = plt.subplots(figsize=(6, 4.2))
for cat in ORDEN_CATEGORIAS:
    idx_cat = categoria_por_hora[categoria_por_hora == cat].index
    ax.scatter(mean_kc_planta.loc[idx_cat],
               std_kc_planta.loc[idx_cat],
               s=8,
               alpha=0.6,
               color=colores_categoria[cat],
               label=cat)

ax.set_xlabel('Kc promedio por hora')
ax.set_ylabel('Desv. estándar de Kc (intra-hora)')
ax.legend(markerscale=2, frameon=True, framealpha=0.7)
ax.grid(alpha=0.3)
plt.tight_layout()
os.makedirs(DIR_FIGURA, exist_ok=True)
plt.savefig(RUTA_FIGURA, dpi=300, transparent=True)
plt.show()

# ============================================================
# FIGURA: sensibilidad de la cantidad de horas en Caso A al umbral
# ============================================================
umbrales_prueba = np.arange(0.030, 0.070, 0.001)
conteos = [(df_horas['std_espacial'] > u).sum() for u in umbrales_prueba]

fig1, ax1 = plt.subplots(figsize=(9, 5))
ax1.plot(umbrales_prueba, conteos, color='steelblue')
ax1.axvline(UMBRAL_STD_ESPACIAL,
            color='crimson',
            linestyle='--',
            label=f'Umbral ({UMBRAL_STD_ESPACIAL})')
ax1.set_xlabel('Umbral de desviación estándar espacial de Kc')
ax1.set_ylabel('N.º de horas con alta variabilidad espacial')
ax1.legend()
ax1.grid(alpha=0.3)
plt.tight_layout()
plt.show()
