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
# Carga y preparación de datos
# ============================================================
RUTA_MEAS = rutas.DATOS_PROCESADOS
matriz_kc = pd.read_csv(RUTA_MEAS / 'matriz_kc_modelo_ghi.csv', index_col=0)
matriz_kc.index = pd.to_datetime(matriz_kc.index)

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
# ============================================================
PERCENTIL_UMBRAL = 95
umbral_std_espacial = df_horas['std_espacial'].quantile(PERCENTIL_UMBRAL / 100)

horas_alta_var_espacial = df_horas.index[df_horas['std_espacial'] >
                                         umbral_std_espacial]
horas_resto = df_horas.index[df_horas['std_espacial'] <= umbral_std_espacial]

print(
    f'\nCaso A (alta variabilidad espacial, por construcción): {len(horas_alta_var_espacial)} horas '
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
df_stack_alta_var = df_stack[df_stack['timestamp'].isin(
    horas_alta_var_espacial)].copy()
df_stack_alta_var['categoria'] = 'alta_variabilidad_espacial'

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
# IDENTIFICACIÓN DEL CASO B
# Horas del "resto" (no capturadas por el umbral espacial) donde las 4 secciones
# NO coinciden en la misma categoria.
# ============================================================
pivot_categorias = df_stack_resto.pivot(index='timestamp',
                                        columns='lugar',
                                        values='categoria')
pivot_categorias = pivot_categorias[cols]  # orden consistente de columnas

n_categorias_distintas = pivot_categorias.nunique(axis=1)

horas_consistentes = n_categorias_distintas[n_categorias_distintas == 1].index
horas_caso_B = n_categorias_distintas[n_categorias_distintas > 1].index

print(f'\n=== CASO B ===')
print(
    f'Horas consistentes (4 secciones de acuerdo): {len(horas_consistentes)} '
    f'({len(horas_consistentes) / len(pivot_categorias):.1%} del resto)')
print(
    f'Horas "Caso B" (secciones en desacuerdo, fuera del umbral espacial): {len(horas_caso_B)} '
    f'({len(horas_caso_B) / len(pivot_categorias):.1%} del resto)')


# Categoria mayoritaria y lugar(es) discrepante(s) por hora de Caso B
def analizar_discrepancia(fila):
    conteo = fila.value_counts()
    mayoria = conteo.index[0]
    n_mayoria = conteo.iloc[0]
    discrepantes = fila[fila != mayoria].index.tolist()
    tipo_split = f'{n_mayoria}-{4 - n_mayoria}' if len(
        conteo) == 2 else '/'.join(str(v) for v in conteo.values)
    return pd.Series({
        'categoria_mayoritaria':
        mayoria if n_mayoria > 2 else 'empate',
        'lugares_discrepantes':
        ','.join(discrepantes) if n_mayoria > 2 else 'empate_sin_mayoria',
        'tipo_split':
        tipo_split,
    })


df_caso_B = pivot_categorias.loc[horas_caso_B].apply(analizar_discrepancia,
                                                     axis=1)
df_caso_B = df_caso_B.join(
    df_horas.loc[horas_caso_B])  # agregamos std_espacial de esa hora

print(
    '\nDistribución de tipo de split en Caso B (ej. "3-1" = 3 lugares de acuerdo, 1 distinto):'
)
print(df_caso_B['tipo_split'].value_counts())

# ============================================================
# DIAGNÓSTICO 1: cuán "cerca" del umbral espacial están las horas de Caso B
# (si están pegadas al umbral, refuerza la idea de que el corte simplemente
# las dejó afuera por poco, y que son heterogeneidad real no capturada)
# ============================================================
fig1, ax1 = plt.subplots(figsize=(9, 5))
ax1.hist(df_horas.loc[horas_consistentes, 'std_espacial'],
         bins=60,
         alpha=0.6,
         label='Horas consistentes',
         color='steelblue',
         density=True)
ax1.hist(df_horas.loc[horas_caso_B, 'std_espacial'],
         bins=60,
         alpha=0.6,
         label='Horas Caso B',
         color='crimson',
         density=True)
ax1.axvline(umbral_std_espacial,
            color='black',
            linestyle='--',
            label=f'Umbral percentil {PERCENTIL_UMBRAL}')
ax1.set_xlabel('std_espacial (esa hora)')
ax1.set_ylabel('Densidad')
ax1.set_title('¿Las horas de Caso B están cerca del umbral espacial?')
ax1.legend()
ax1.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# DIAGNÓSTICO 2: ¿algún lugar es sistemáticamente el "raro" en los desacuerdos?
# Si un sensor concentra la mayoría de las discrepancias, es señal de posible
# problema de instrumento/QC en vez de heterogeneidad real.
# ============================================================
splits_claros = df_caso_B[df_caso_B['categoria_mayoritaria'] != 'empate']
conteo_lugar_discrepante = pd.Series([
    lugar for lugares in splits_claros['lugares_discrepantes']
    for lugar in lugares.split(',')
]).value_counts().reindex(cols, fill_value=0)

fig2, ax2 = plt.subplots(figsize=(8, 5))
ax2.bar(conteo_lugar_discrepante.index,
        conteo_lugar_discrepante.values,
        color='darkorange')
ax2.set_ylabel('Cantidad de veces que aparece como "el distinto"')
ax2.set_title(
    '¿Algún lugar concentra las discrepancias del Caso B? (splits 3-1)')
ax2.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

print(
    '\nCantidad de veces que cada lugar aparece como discrepante (splits 3-1):'
)
print(conteo_lugar_discrepante)

# ============================================================
# DIAGNÓSTICO 3: scatter kc_mean vs kc_std por lugar, marcando Caso B aparte
# ============================================================
df_stack_resto['es_caso_B'] = df_stack_resto['timestamp'].isin(horas_caso_B)

fig3, axes3 = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
axes3 = axes3.flatten()

for ax, col in zip(axes3, cols):
    sub = df_stack_resto[df_stack_resto['lugar'] == col]
    sub_ok = sub[~sub['es_caso_B']]
    sub_b = sub[sub['es_caso_B']]
    ax.scatter(sub_ok['kc_mean'],
               sub_ok['kc_std'],
               s=12,
               alpha=0.4,
               color='gray',
               label='Consistente' if col == cols[0] else None)
    ax.scatter(sub_b['kc_mean'],
               sub_b['kc_std'],
               s=20,
               alpha=0.9,
               color='crimson',
               label='Caso B' if col == cols[0] else None)
    ax.set_title(col)
    ax.set_xlabel('Kc promedio por hora')
    ax.set_ylabel('Desv. std Kc (dentro de la hora)')
    ax.grid(alpha=0.3)

fig3.legend(loc='center left', bbox_to_anchor=(0.99, 0.5))
plt.suptitle('Horas de Caso B (rojo) dentro del espacio Kc_mean / Kc_std')
plt.tight_layout()
plt.show()

# ============================================================
# DIAGNÓSTICO 4: inspección visual (series de 5 min) de una muestra de horas Caso B
# Priorizamos las mas cercanas al umbral (limite del Caso A) como primer chequeo,
# y por completitud de la ventana de contexto (igual criterio que usamos antes).
# ============================================================
VENTANA_CONTEXTO = pd.Timedelta(hours=1)
MUESTRAS_ESPERADAS_VENTANA = MUESTRAS_ESPERADAS_HORA * 3
MIN_FRACCION_VENTANA = 0.8
N_MUESTRAS_CASO_B = 6


def completitud_ventana(ts, lugar):
    ts = pd.Timestamp(ts)
    ventana_ini = ts - VENTANA_CONTEXTO
    ventana_fin = ts + pd.Timedelta(hours=1) + VENTANA_CONTEXTO
    datos = matriz_kc.loc[ventana_ini:ventana_fin, lugar]
    return datos.notna().sum()


# ordenamos por cercania al umbral (de mas cerca a mas lejos) para inspeccionar primero
# los casos "borderline" mas plausibles de ser heterogeneidad real no capturada
candidatos = df_caso_B.sort_values('std_espacial', ascending=False)

muestras_caso_B = []
for ts, fila in candidatos.iterrows():
    # chequeamos completitud de ventana para las 4 columnas (mostramos las 4 igual)
    ok = all(
        completitud_ventana(ts, lugar) >= MUESTRAS_ESPERADAS_VENTANA *
        MIN_FRACCION_VENTANA for lugar in cols)
    if ok:
        muestras_caso_B.append(ts)
    if len(muestras_caso_B) >= N_MUESTRAS_CASO_B:
        break

print(
    f'\nHoras de Caso B elegidas para inspección visual (mas cercanas al umbral, '
    f'ventana >= {MIN_FRACCION_VENTANA:.0%} completa): {len(muestras_caso_B)}')

if len(muestras_caso_B) > 0:
    fig4, axes4 = plt.subplots(len(muestras_caso_B),
                               1,
                               figsize=(11, 3 * len(muestras_caso_B)),
                               sharey=True,
                               squeeze=False)
    axes4 = axes4.flatten()

    for ax, ts in zip(axes4, muestras_caso_B):
        ts = pd.Timestamp(ts)
        ventana_ini = ts - VENTANA_CONTEXTO
        ventana_fin = ts + pd.Timedelta(hours=1) + VENTANA_CONTEXTO
        datos_ventana = matriz_kc.loc[ventana_ini:ventana_fin]

        fila = df_caso_B.loc[ts]
        for col in cols:
            ax.plot(datos_ventana.index,
                    datos_ventana[col],
                    marker='.',
                    markersize=3,
                    linewidth=1.2,
                    label=col,
                    alpha=0.85)

        ax.axvspan(ts, ts + pd.Timedelta(hours=1), color='orange', alpha=0.15)
        ax.axhline(1.0, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
        ax.set_xlim(ventana_ini, ventana_fin)
        ax.set_title(
            f"{ts:%Y-%m-%d %H:%M} — split: {fila['tipo_split']} — "
            f"std_espacial={fila['std_espacial']:.3f} (umbral={umbral_std_espacial:.3f})"
        )
        ax.set_ylabel('Kc (5 min)')
        ax.grid(alpha=0.3)

    axes4[-1].set_xlabel('Hora')
    axes4[0].legend(loc='upper right', fontsize=8)
    plt.suptitle(
        'Inspección visual de horas Caso B\n'
        '(sombreado = hora clasificada; revisar saltos/caídas abruptas en un solo sensor = posible error de instrumento)'
    )
    plt.tight_layout()
    plt.show()
else:
    print(
        'No se encontraron horas de Caso B con ventana de contexto suficientemente completa; '
        'considera bajar MIN_FRACCION_VENTANA.')

# df_caso_B queda disponible para revisión manual:
# columnas: categoria_mayoritaria, lugares_discrepantes, tipo_split, std_espacial
print('\ndf_caso_B (primeras filas) para revisión manual:')
print(df_caso_B.head(20))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from config import LATdeg, LONdeg
from pvlib import solarposition

# ============================================================
# Carga y preparación de datos (igual que en scripts anteriores)
# ============================================================
RUTA_MEAS = rutas.DATOS_PROCESADOS
matriz_kc = pd.read_csv(RUTA_MEAS / 'matriz_kc_modelo_ghi.csv', index_col=0)
matriz_kc.index = pd.to_datetime(matriz_kc.index)

cols = ['KC_CT1_NORTE', 'KC_CT1_SUR', 'KC_CT2_NORTE', 'KC_CT2_SUR']
matriz_kc = matriz_kc[cols]

tz = 'America/Montevideo'  # <-- ajustar si corresponde
idx_tz = matriz_kc.index
if idx_tz.tz is None:
    idx_tz = idx_tz.tz_localize(tz)

solpos = solarposition.get_solarposition(idx_tz, LATdeg, LONdeg)
altura_solar = solpos['apparent_elevation']
azimut_solar = solpos['azimuth']
altura_solar.index = matriz_kc.index
azimut_solar.index = matriz_kc.index

mask_sol = altura_solar > 10
matriz_kc = matriz_kc[mask_sol]

grupo_hora = matriz_kc.groupby(matriz_kc.index.floor('h'))
kc_hora_mean = grupo_hora.mean()
kc_hora_count = grupo_hora.count()

diffs = matriz_kc.index.to_series().diff().dropna()
cadencia = diffs.mode()[0]
MUESTRAS_ESPERADAS_HORA = int(pd.Timedelta(hours=1) / cadencia)
MIN_FRACCION_COMPLETA = 0.7
min_muestras_requeridas = MUESTRAS_ESPERADAS_HORA * MIN_FRACCION_COMPLETA
horas_completas = kc_hora_count.index[(kc_hora_count
                                       >= min_muestras_requeridas).all(axis=1)]
kc_hora_mean = kc_hora_mean.loc[horas_completas]

print(
    f'Horas completas disponibles para el analisis de sesgo: {len(kc_hora_mean)}'
)

# ============================================================
# SESGO DE CT1_SUR: diferencia contra la MEDIANA de los otros 3 sensores
# (mediana en vez de promedio: mas robusta si otro sensor tambien tiene ruido puntual)
# ============================================================
LUGAR_FOCO = 'KC_CT1_SUR'
otros = [c for c in cols if c != LUGAR_FOCO]

otros_mediana = kc_hora_mean[otros].median(axis=1)
diff_sur = kc_hora_mean[
    LUGAR_FOCO] - otros_mediana  # sesgo absoluto (en unidades de Kc)

df_sesgo = pd.DataFrame({
    'diff_sur': diff_sur,
    'kc_sur': kc_hora_mean[LUGAR_FOCO],
    'kc_otros_mediana': otros_mediana,
})
df_sesgo['hora_dia'] = df_sesgo.index.hour
df_sesgo['mes'] = df_sesgo.index.month
df_sesgo = df_sesgo.dropna()

print(
    f'\nSesgo promedio de {LUGAR_FOCO} vs mediana del resto: {df_sesgo["diff_sur"].mean():.4f}'
)
print(f'Fraccion de horas con sesgo negativo (CT1_SUR por debajo): '
      f'{(df_sesgo["diff_sur"] < 0).mean():.1%}')

# ============================================================
# GRAFICO 1: sesgo por hora del dia (boxplot)
# ============================================================
fig1, ax1 = plt.subplots(figsize=(10, 5))
horas_orden = sorted(df_sesgo['hora_dia'].unique())
datos_por_hora = [
    df_sesgo.loc[df_sesgo['hora_dia'] == h, 'diff_sur'].values
    for h in horas_orden
]
ax1.boxplot(datos_por_hora,
            positions=horas_orden,
            widths=0.6,
            showfliers=False)
ax1.axhline(0, color='red', linestyle='--', linewidth=1)
ax1.set_xlabel('Hora del día')
ax1.set_ylabel(f'Kc({LUGAR_FOCO}) - mediana(resto)')
ax1.set_title(f'Sesgo de {LUGAR_FOCO} respecto al resto, por hora del día')
ax1.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# GRAFICO 2: sesgo por mes (boxplot)
# ============================================================
fig2, ax2 = plt.subplots(figsize=(10, 5))
meses_orden = sorted(df_sesgo['mes'].unique())
datos_por_mes = [
    df_sesgo.loc[df_sesgo['mes'] == m, 'diff_sur'].values for m in meses_orden
]
ax2.boxplot(datos_por_mes, positions=meses_orden, widths=0.6, showfliers=False)
ax2.axhline(0, color='red', linestyle='--', linewidth=1)
ax2.set_xlabel('Mes')
ax2.set_ylabel(f'Kc({LUGAR_FOCO}) - mediana(resto)')
ax2.set_title(f'Sesgo de {LUGAR_FOCO} respecto al resto, por mes')
ax2.set_xticks(meses_orden)
ax2.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# GRAFICO 3: mapa de calor (mes x hora) del sesgo promedio
# Este es el mas revelador para sombreado estructural: si el patron depende
# de la geometria solar (mes + hora), deberia verse una zona clara con signo
# consistente, no ruido aleatorio.
# ============================================================
tabla_sesgo = df_sesgo.pivot_table(index='mes',
                                   columns='hora_dia',
                                   values='diff_sur',
                                   aggfunc='mean')

fig3, ax3 = plt.subplots(figsize=(12, 6))
vmax = np.nanmax(np.abs(tabla_sesgo.values))
im = ax3.pcolormesh(tabla_sesgo.columns,
                    tabla_sesgo.index,
                    tabla_sesgo.values,
                    cmap='RdBu_r',
                    vmin=-vmax,
                    vmax=vmax,
                    shading='auto')
fig3.colorbar(im, ax=ax3, label=f'Sesgo promedio Kc({LUGAR_FOCO} - resto)')
ax3.set_xlabel('Hora del día')
ax3.set_ylabel('Mes')
ax3.set_title(
    f'Mapa de sesgo de {LUGAR_FOCO}: ¿depende de la geometría solar (mes x hora)?'
)
ax3.set_yticks(meses_orden)
plt.tight_layout()
plt.show()

# ============================================================
# GRAFICO 4: sesgo vs azimut solar (chequeo directo de hipotesis de sombreado
# por estructura, ya que el sombreado de modulos cercanos depende del azimut,
# no solo de la hora reloj)
# ============================================================
azimut_hora = azimut_solar.groupby(azimut_solar.index.floor('h')).mean()
df_sesgo['azimut_solar'] = azimut_hora.reindex(df_sesgo.index)

fig4, ax4 = plt.subplots(figsize=(10, 5))
ax4.scatter(df_sesgo['azimut_solar'],
            df_sesgo['diff_sur'],
            s=8,
            alpha=0.3,
            color='steelblue')
ax4.axhline(0, color='red', linestyle='--', linewidth=1)
ax4.set_xlabel('Azimut solar (°)')
ax4.set_ylabel(f'Kc({LUGAR_FOCO}) - mediana(resto)')
ax4.set_title(f'Sesgo de {LUGAR_FOCO} vs azimut solar')
ax4.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print(
    '\ndf_sesgo queda disponible para inspeccion adicional '
    '(columnas: diff_sur, kc_sur, kc_otros_mediana, hora_dia, mes, azimut_solar)'
)
