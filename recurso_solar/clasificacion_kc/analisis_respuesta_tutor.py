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

# ============================================================
# Carga y preparación de datos (igual que en scripts anteriores)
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

tz = 'America/Montevideo'  # <-- ajustar si corresponde
idx_tz = matriz_kc.index
if idx_tz.tz is None:
    idx_tz = idx_tz.tz_localize(tz)

solpos = solarposition.get_solarposition(idx_tz, LATdeg, LONdeg)
altura_solar_5min = solpos['apparent_elevation']
altura_solar_5min.index = matriz_kc.index

ALTURA_MIN_BASE = 10
mask_sol = altura_solar_5min > ALTURA_MIN_BASE
matriz_kc = matriz_kc[mask_sol]
altura_solar_5min = altura_solar_5min[
    mask_sol]  # nos quedamos con la altura de los puntos usados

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

# Altura solar promedio por hora (entre los puntos de 5 min ya filtrados por ALTURA_MIN_BASE)
altura_hora_mean = altura_solar_5min.groupby(
    altura_solar_5min.index.floor('h')).mean()
altura_hora_mean = altura_hora_mean.loc[horas_completas]

std_entre_series = kc_hora_mean.std(axis=1)
df_horas = pd.DataFrame({
    'std_espacial': std_entre_series,
    'altura_solar': altura_hora_mean
}).dropna()

print(f'Horas completas disponibles: {len(df_horas)}')

# ============================================================
# PARTE 1: sensibilidad del umbral de variabilidad espacial
# ============================================================
PERCENTIL_ACTUAL = 95
umbral_actual = df_horas['std_espacial'].quantile(PERCENTIL_ACTUAL / 100)
print(f'\n=== PARTE 1: sensibilidad del umbral ===')
print(f'Umbral actual (percentil {PERCENTIL_ACTUAL}): {umbral_actual:.4f}')

UMBRAL_PROPUESTO = 0.050
n_actual = (df_horas['std_espacial'] > umbral_actual).sum()
n_propuesto = (df_horas['std_espacial'] > UMBRAL_PROPUESTO).sum()
percentil_equivalente = (df_horas['std_espacial']
                         <= UMBRAL_PROPUESTO).mean() * 100

print(
    f'Con umbral={umbral_actual:.4f} (percentil {PERCENTIL_ACTUAL}): {n_actual} horas en Caso A'
)
print(
    f'Con umbral={UMBRAL_PROPUESTO:.4f} (equivale a percentil {percentil_equivalente:.1f}): '
    f'{n_propuesto} horas en Caso A')
print(
    f'Diferencia: +{n_propuesto - n_actual} horas ({(n_propuesto - n_actual) / n_actual:.1%} mas)'
)

# Barrido de umbrales para ver que tan brusco es el cambio (evitar un "salto" raro)
umbrales_prueba = np.arange(0.030, 0.070, 0.001)
conteos = [(df_horas['std_espacial'] > u).sum() for u in umbrales_prueba]

fig1, ax1 = plt.subplots(figsize=(9, 5))
ax1.plot(umbrales_prueba, conteos, color='steelblue')
ax1.axvline(umbral_actual,
            color='black',
            linestyle='--',
            label=f'Umbral actual (P{PERCENTIL_ACTUAL}={umbral_actual:.3f})')
ax1.axvline(UMBRAL_PROPUESTO,
            color='crimson',
            linestyle='--',
            label=f'Umbral propuesto ({UMBRAL_PROPUESTO})')
ax1.set_xlabel('Umbral de std_espacial')
ax1.set_ylabel('Cantidad de horas que caerian en Caso A')
ax1.set_title(
    'Sensibilidad: cantidad de horas en Caso A segun el umbral elegido')
ax1.legend()
ax1.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# PARTE 2: ¿el sesgo de CT1_SUR se atenua si exigimos una altura solar mas alta
# (especificamente para ESTE analisis, no para el filtro general de todo el dataset)?
# ============================================================
print(f'\n=== PARTE 2: restringiendo altura solar minima ===')

LUGAR_FOCO = 'KC_CT1_SUR'
otros = [c for c in cols if c != LUGAR_FOCO]
otros_mediana = kc_hora_mean[otros].median(axis=1)
diff_sur = kc_hora_mean[LUGAR_FOCO] - otros_mediana

df_sesgo = pd.DataFrame({
    'diff_sur': diff_sur
}).join(df_horas[['altura_solar']])
df_sesgo['hora_dia'] = df_sesgo.index.hour
df_sesgo = df_sesgo.dropna()

ALTURAS_A_PROBAR = [10, 15, 20, 25]
fig2, axes2 = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
axes2 = axes2.flatten()

for ax, alt_min in zip(axes2, ALTURAS_A_PROBAR):
    sub = df_sesgo[df_sesgo['altura_solar'] > alt_min]
    horas_orden = sorted(sub['hora_dia'].unique())
    datos_por_hora = [
        sub.loc[sub['hora_dia'] == h, 'diff_sur'].values for h in horas_orden
    ]
    ax.boxplot(datos_por_hora,
               positions=horas_orden,
               widths=0.6,
               showfliers=False)
    ax.axhline(0, color='red', linestyle='--', linewidth=1)
    ax.set_title(f'Altura solar > {alt_min}° (n={len(sub)} horas)')
    ax.set_xlabel('Hora del día')
    ax.set_ylabel(f'Kc({LUGAR_FOCO}) - mediana(resto)')
    ax.grid(alpha=0.3)

plt.suptitle(
    f'Sesgo de {LUGAR_FOCO}: ¿se atenua exigiendo mayor altura solar?')
plt.tight_layout()
plt.show()

# ============================================================
# PARTE 3: mismo boxplot de sesgo, pero para los OTROS 3 sensores
# (para confirmar si estan "limpios" o si tambien muestran algo raro)
# ============================================================
print(f'\n=== PARTE 3: sesgo de los otros sensores ===')

fig3, axes3 = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
axes3 = axes3.flatten()

for ax, lugar in zip(axes3, cols):
    otros_l = [c for c in cols if c != lugar]
    otros_med_l = kc_hora_mean[otros_l].median(axis=1)
    diff_l = (kc_hora_mean[lugar] - otros_med_l).dropna()

    df_tmp = pd.DataFrame({'diff': diff_l})
    df_tmp['hora_dia'] = df_tmp.index.hour

    horas_orden = sorted(df_tmp['hora_dia'].unique())
    datos_por_hora = [
        df_tmp.loc[df_tmp['hora_dia'] == h, 'diff'].values for h in horas_orden
    ]
    ax.boxplot(datos_por_hora,
               positions=horas_orden,
               widths=0.6,
               showfliers=False)
    ax.axhline(0, color='red', linestyle='--', linewidth=1)
    ax.set_title(lugar)
    ax.set_xlabel('Hora del día')
    ax.set_ylabel('Kc(lugar) - mediana(resto)')
    ax.grid(alpha=0.3)

    print(f'{lugar}: sesgo promedio = {diff_l.mean():.4f} | '
          f'fraccion negativa = {(diff_l < 0).mean():.1%}')

plt.suptitle(
    'Sesgo por hora del día — comparación entre los 4 sensores (misma escala)')
plt.tight_layout()
plt.show()
