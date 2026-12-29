import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from modelo_planta.planta_completa import planta_completa
from recurso_solar.utils.utils_general import calcular_metricas
from modelo_planta.planta_completa_ajuste_cuadratico import aplicar_ajuste_cuadratico

# ============================================================
# CONSTANTES
# ============================================================
DT_HORAS = 10.0 / 60.0
P_STC = 13346.28
G_STC = 1000.0

# ============================================================
# RUTAS
# ============================================================
RUTA_MEAS = rutas.DATOS_PROCESADOS
ruta_ghi_ct1 = RUTA_MEAS / 'GHI_filtrada_completada_CT1.csv'  #Ahora 10 minutal
ruta_ghi_ct2 = RUTA_MEAS / 'GHI_filtrada_completada_CT2.csv'
ruta_temp = rutas.TEMPERATURAS
RUTA_POTENCIA = rutas.DATOS_PROCESADOS / "potencia_activa_exportada.csv"
ruta_eliminados = RUTA_MEAS / 'eliminados_bandas_v3.csv'
RUTA_CLASIFICACION = RUTA_MEAS / 'clasificacion_horaria_kc.csv'

# ============================================================
# CARGA DE ÍNDICES A ELIMINAR
# ============================================================
df_eliminados = pd.read_csv(ruta_eliminados, index_col=0)
idx_eliminados = pd.to_datetime(df_eliminados.index)

# ============================================================
# CARGA DE GHI (2 SENSORES, PROMEDIADOS)
# ============================================================
ghi_ct1 = pd.read_csv(ruta_ghi_ct1, index_col=0)
ghi_ct1.index = pd.to_datetime(ghi_ct1.index)
print(f'Columnas en {ruta_ghi_ct1}: {list(ghi_ct1.columns)}')
ghi_ct1 = ghi_ct1.iloc[:, 0]  # <-- ajustar si hay mas de una columna relevante

ghi_ct2 = pd.read_csv(ruta_ghi_ct2, index_col=0)
ghi_ct2.index = pd.to_datetime(ghi_ct2.index)
print(f'Columnas en {ruta_ghi_ct2}: {list(ghi_ct2.columns)}')
ghi_ct2 = ghi_ct2.iloc[:, 0]  # <-- ajustar si hay mas de una columna relevante

idx_comun_ghi = ghi_ct1.index.intersection(ghi_ct2.index)
ghi_prom = pd.concat(
    {
        'ct1': ghi_ct1.loc[idx_comun_ghi],
        'ct2': ghi_ct2.loc[idx_comun_ghi]
    },
    axis=1).mean(axis=1)
ghi_prom = ghi_prom.rename('GHI(W/m2)')

# ============================================================
# CARGA DE TEMPERATURA (promedio CT1 + CT2)
# ============================================================
df_temp = pd.read_csv(ruta_temp, index_col=0)
df_temp.index = pd.to_datetime(df_temp.index)

col_temp_ct1 = f"{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)"
col_temp_ct2 = f"{NOMBRE_PLANTA} - Meteo CT2 - METEO TEMPERATURA AMBIENTE (ºC)"
temp = df_temp[[col_temp_ct1, col_temp_ct2]].mean(axis=1)
temp = temp.resample('10min', label='right', closed='right').mean()

idx_comun = ghi_prom.index.intersection(temp.index)
ghi_prom = ghi_prom.loc[idx_comun]
temp = temp.loc[idx_comun]

# ============================================================
# CARGA DE POTENCIA MEDIDA
# ============================================================
df_pot = pd.read_csv(RUTA_POTENCIA, index_col=0)
df_pot.index = pd.to_datetime(df_pot.index)
df_pot = df_pot.drop(index=idx_eliminados, errors='ignore')
print(f'\nColumnas en {RUTA_POTENCIA}: {list(df_pot.columns)}')
pot = df_pot[
    f"{NOMBRE_PLANTA} - Meter Satec PPC - POTENCIA ACTIVA EXPORTADA (kW)"]  # <-- ajustar si cambia
pot = pot.drop(index=idx_eliminados, errors='ignore')
# ============================================================
# EJECUCIÓN DEL MODELO
# ============================================================
ghi_input = ghi_prom.to_frame(
)  # 1 columna -> se aplica igual a toda la planta (ambos centros)
df_res_planta = planta_completa(ghi_input, temp.squeeze(), offset_seg=300)

pac = (df_res_planta['P_Neta_W'] / 1000.0).squeeze()  # [kW]
pot = pot.squeeze()
pot = pot.resample('10min', label='right', closed='right').mean()

# ============================================================
# SINCRONIZACIÓN
# ============================================================
idx_sincro = pot.index.intersection(pac.index)
df_sincro = pd.concat({
    'pot': pot.loc[idx_sincro],
    'pac': pac.loc[idx_sincro]
},
                      axis=1).dropna()

pot_filtrada = df_sincro['pot']
pac_filtrada = df_sincro['pac']
pac_sin_ajuste = pac_filtrada.copy()  # para comparacion posterior
pac_filtrada = aplicar_ajuste_cuadratico(pac_filtrada)
idx_limpio = df_sincro.index

gti_modelado = df_res_planta.loc[idx_limpio,
                                 'GTI_Wm2']  # GTI ya transpuesto por el modelo

# ============================================================
# MÉTRICAS GLOBALES (sin ajuste)
# ============================================================
metricas_globales = calcular_metricas(pot_filtrada, pac_sin_ajuste)
print('\n=== MÉTRICAS GLOBALES (todo el período, SIN AJUSTE) ===')
for k, v in metricas_globales.items():
    print(f'{k}: {v:.6f}')

# ============================================================
# MÉTRICAS GLOBALES (referencia, todo el período)
# ============================================================
metricas_globales = calcular_metricas(pot_filtrada, pac_filtrada)
print('\n=== MÉTRICAS GLOBALES (todo el período) ===')
for k, v in metricas_globales.items():
    print(f'{k}: {v:.6f}')

# ============================================================
# CRUCE CON LA CLASIFICACIÓN
# ============================================================
df_clasif = pd.read_csv(RUTA_CLASIFICACION,
                        parse_dates=['timestamp']).set_index('timestamp')

print(df_clasif)
df_modelo = pd.DataFrame(
    {
        'P_med': pot_filtrada,
        'P_mod': pac_filtrada,
        'GTI_modelado': gti_modelado,
    },
    index=idx_limpio)
df_modelo['hora'] = df_modelo.index.floor('h')
df_modelo = df_modelo.join(df_clasif['categoria'], on='hora')
print(df_modelo)

print(
    f'\nRegistros 5-min con categoría asignada: {df_modelo["categoria"].notna().sum()} de {len(df_modelo)}'
)

ORDEN_CATEGORIAS_PRINCIPAL = [
    'cielo_claro', 'cielo_cubierto', 'nubosidad_variable',
    'alta_variabilidad_espacial'
]

# ============================================================
# CRUCE CON LA CLASIFICACIÓN SIN AJUSTE
# ============================================================
df_modelo_sin_ajuste = pd.DataFrame(
    {
        'P_med': pot_filtrada,
        'P_mod': pac_sin_ajuste,
        'GTI_modelado': gti_modelado,
    },
    index=idx_limpio)
df_modelo_sin_ajuste['hora'] = df_modelo_sin_ajuste.index.floor('h')
df_modelo_sin_ajuste = df_modelo_sin_ajuste.join(df_clasif['categoria'],
                                                 on='hora')
# ============================================================
# TABLA 1: métricas de calcular_metricas, por categoría
# ============================================================
filas_metricas = {}
for cat in ORDEN_CATEGORIAS_PRINCIPAL:
    sub = df_modelo[df_modelo['categoria'] == cat]
    if len(sub) == 0:
        continue
    metricas_cat = dict(calcular_metricas(sub['P_med'], sub['P_mod']))
    metricas_cat['n_registros'] = len(sub)
    filas_metricas[cat] = metricas_cat

tabla_metricas = pd.DataFrame(filas_metricas).T.reindex(
    ORDEN_CATEGORIAS_PRINCIPAL)

print(
    '\n=== TABLA 1: métricas del modelo (calcular_metricas) por categoría ===')
print(tabla_metricas)
# ============================================================
# TABLA 1B: métricas de calcular_metricas, por categoría, SIN AJUSTE
# ============================================================

filas_metricas_sin_ajuste = {}
for cat in ORDEN_CATEGORIAS_PRINCIPAL:
    sub = df_modelo_sin_ajuste[df_modelo_sin_ajuste['categoria'] == cat]
    if len(sub) == 0:
        continue
    metricas_cat = dict(calcular_metricas(sub['P_med'], sub['P_mod']))
    metricas_cat['n_registros'] = len(sub)
    filas_metricas_sin_ajuste[cat] = metricas_cat

tabla_metricas_sin_ajuste = pd.DataFrame(filas_metricas_sin_ajuste).T.reindex(
    ORDEN_CATEGORIAS_PRINCIPAL)

print(
    '\n=== TABLA 1B: métricas del modelo (calcular_metricas) por categoría, SIN AJUSTE ==='
)
print(tabla_metricas_sin_ajuste)

# ============================================================
# TABLA 2: PR medido vs modelo, por categoría (mismo filtro GTI>=100 que el script original)
# ============================================================
df_pr_modelo = df_modelo[df_modelo['GTI_modelado'] >= 100.0].copy()
df_pr_modelo['e_medida_kwh'] = df_pr_modelo['P_med'] * DT_HORAS
df_pr_modelo['e_modelo_kwh'] = df_pr_modelo['P_mod'] * DT_HORAS
df_pr_modelo['irradiacion_kwh_m2'] = (df_pr_modelo['GTI_modelado'] /
                                      G_STC) * DT_HORAS
df_pr_modelo['e_teorica_kwh'] = df_pr_modelo['irradiacion_kwh_m2'] * P_STC

filas_pr = {}
for cat in ORDEN_CATEGORIAS_PRINCIPAL:
    sub = df_pr_modelo[df_pr_modelo['categoria'] == cat]
    if len(sub) == 0:
        continue
    e_medida_kwh = sub['e_medida_kwh'].sum()
    e_modelo_kwh = sub['e_modelo_kwh'].sum()
    e_teorica_kwh = sub['e_teorica_kwh'].sum()
    pr_medido = (e_medida_kwh / e_teorica_kwh) * 100.0
    pr_modelo = (e_modelo_kwh / e_teorica_kwh) * 100.0
    error_pr_rel = ((pr_modelo - pr_medido) / pr_medido) * 100.0
    filas_pr[cat] = {
        'n_registros': len(sub),
        'e_medida_kwh': e_medida_kwh,
        'e_modelo_kwh': e_modelo_kwh,
        'e_teorica_kwh': e_teorica_kwh,
        'PR_medido_%': pr_medido,
        'PR_modelo_%': pr_modelo,
        'error_pr_relativo_%': error_pr_rel,
    }

tabla_pr_modelo = pd.DataFrame(filas_pr).T.reindex(ORDEN_CATEGORIAS_PRINCIPAL)

print('\n=== TABLA 2: PR medido vs modelo, por categoría, CON AJUSTE ===')
print(tabla_pr_modelo)

# ============================================================
# GRÁFICO 1: scatter P medida vs P modelo, por categoría
# ============================================================
fig1, axes1 = plt.subplots(2, 2, figsize=(11, 10), sharex=True, sharey=True)
axes1 = axes1.flatten()

for ax, cat in zip(axes1, ORDEN_CATEGORIAS_PRINCIPAL):
    sub = df_modelo[df_modelo['categoria'] == cat]
    ax.scatter(sub['P_med'], sub['P_mod'], s=4, alpha=0.3, color='darkblue')
    if len(sub) > 0:
        val_min = min(sub['P_med'].min(), sub['P_mod'].min())
        val_max = max(sub['P_med'].max(), sub['P_mod'].max())
        ax.plot([val_min, val_max], [val_min, val_max],
                'r--',
                linewidth=1.2,
                label='Línea 1:1')
    ax.set_title(f'{cat} (n={len(sub)})')
    ax.set_xlabel('P medida [kW]')
    ax.set_ylabel('P modelo [kW]')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

plt.suptitle('P medida vs P modelo, por categoría de nubosidad')
plt.tight_layout()
plt.show()

# ============================================================
# GRÁFICO 2: barras de PR medido vs modelo, por categoría
# ============================================================
fig2, ax2 = plt.subplots(figsize=(10, 5))
x = np.arange(len(ORDEN_CATEGORIAS_PRINCIPAL))
ancho = 0.35
ax2.bar(x - ancho / 2,
        tabla_pr_modelo['PR_medido_%'],
        width=ancho,
        label='PR medido',
        color='steelblue')
ax2.bar(x + ancho / 2,
        tabla_pr_modelo['PR_modelo_%'],
        width=ancho,
        label='PR modelo',
        color='darkorange')
ax2.set_xticks(x)
ax2.set_xticklabels(ORDEN_CATEGORIAS_PRINCIPAL)
ax2.set_ylabel('PR (%)')
ax2.set_title('PR medido vs modelo, por categoría')
ax2.legend()
ax2.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

# df_modelo y df_pr_modelo quedan disponibles para analisis adicional

# ============================================================
# GRÁFICO 3: rMBD por categoría, sin ajuste vs con ajuste
# ============================================================
rmbd_sin_ajuste = tabla_metricas_sin_ajuste['rMBD']
rmbd_con_ajuste = tabla_metricas['rMBD']

plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
})

fig3, ax3 = plt.subplots(figsize=(10, 4))
x = np.arange(len(ORDEN_CATEGORIAS_PRINCIPAL))
ancho = 0.35

ax3.bar(x - ancho / 2,
        rmbd_sin_ajuste,
        width=ancho,
        label='Sin ajuste',
        color='tab:orange')
ax3.bar(x + ancho / 2,
        rmbd_con_ajuste,
        width=ancho,
        label='Con ajuste',
        color='tab:blue')
ax3.axhline(0, color='black', linewidth=1)
ax3.set_xticks(x)
ax3.set_xticklabels([
    'Cielo claro', 'Cielo cubierto', 'Nubosidad variable',
    'Alta variabilidad espacial'
])
ax3.set_ylabel('rMBD (%)')
ax3.legend(frameon=True, framealpha=0.7)
ax3.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.show()
