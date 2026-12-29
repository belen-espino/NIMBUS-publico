import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
import config
from config import NOMBRE_PLANTA
from equipos.utils.utils_equipos import simular_temp_cell

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# CONSTANTES (igual que en tu código existente)
# ============================================================
DT_HORAS = 5.0 / 60.0  # Paso de integración (5 min) [h]
P_STC = 13346.28  # Potencia pico total instalada en STC [kW]
G_STC = 1000.0  # Irradiancia STC de referencia [W/m²]
GAMMA = config.specs_555["gamma_pmp"] / 100.0  # Coef. de temperatura [1/°C]

RUTA_MEAS = rutas.DATOS_PROCESADOS
RUTA_GTI = RUTA_MEAS / 'GTI_procesada_v6.csv'
RUTA_CLASIFICACION = RUTA_MEAS / 'clasificacion_horaria_kc.csv'

# --- COMPLETAR: ruta y columna de la potencia exportada ---
RUTA_POTENCIA = rutas.DATOS_PROCESADOS / "potencia_activa_exportada.csv"
COLUMNA_POTENCIA = f"{NOMBRE_PLANTA} - Meter Satec PPC - POTENCIA ACTIVA EXPORTADA (kW)"
cols_gti = ['GTI_CT1_NORTE', 'GTI_CT1_SUR', 'GTI_CT2_NORTE', 'GTI_CT2_SUR']

# ============================================================
# CARGA: GTI (5 min) + corrección de desfasaje
# ============================================================
df_gti = pd.read_csv(RUTA_GTI, index_col=0)
df_gti.index = pd.to_datetime(df_gti.index)
print(f'Columnas en {RUTA_GTI}: {list(df_gti.columns)}')
df_gti = df_gti[cols_gti]

# Corrijo corrimiento de datos, esto se determino visualmente (ya verificado antes)
fecha_lim = '2023-12'
shift = 2
mask = df_gti.index < fecha_lim
df_gti.loc[mask] = df_gti.loc[mask].shift(shift)

# GTI de referencia para la planta completa: promedio de los 4 sensores
df_gti['GTI_prom'] = df_gti[cols_gti].mean(axis=1)

# ============================================================
# CARGA: potencia exportada (5 min, mismo indice temporal esperado)
# ============================================================
df_pot = pd.read_csv(RUTA_POTENCIA, index_col=0)
df_pot.index = pd.to_datetime(df_pot.index)
print(f'Columnas en {RUTA_POTENCIA}: {list(df_pot.columns)}')

# ============================================================
# CARGA: temperatura ambiente (5 min), promedio de CT1 y CT2
# ============================================================
df_temp = pd.read_csv(rutas.TEMPERATURAS, index_col=0)
df_temp.index = pd.to_datetime(df_temp.index)
col_ct1 = f"{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)"
col_ct2 = f"{NOMBRE_PLANTA} - Meteo CT2 - METEO TEMPERATURA AMBIENTE (ºC)"
# Reemplazo de ceros anómalos por NaN y promedio (omite NaN)
temp_amb = df_temp[[col_ct1, col_ct2]].replace(0, np.nan).mean(axis=1)

# ============================================================
# CARGA: clasificación horaria
# ============================================================
df_clasif = pd.read_csv(RUTA_CLASIFICACION,
                        parse_dates=['timestamp']).set_index('timestamp')
df_clasif.index = pd.to_datetime(df_clasif.index)

# ============================================================
# ARMADO DEL DATAFRAME 5-MIN COMBINADO
# ============================================================
df_5min = pd.DataFrame({
    'GTI_prom': df_gti['GTI_prom'],
    'P_med': df_pot[COLUMNA_POTENCIA],
}).dropna()

# --- Eliminamos los indices identificados previamente como datos malos ---
ruta_eliminados = rutas.DATOS_PROCESADOS / "eliminados_bandas_v3.csv"
df_eliminados = pd.read_csv(ruta_eliminados, index_col=0)
idx_eliminados = pd.to_datetime(df_eliminados.index)

n_antes = len(df_5min)
df_5min = df_5min.drop(index=idx_eliminados, errors='ignore')
print(f'Filas eliminadas por idx_eliminados: {n_antes - len(df_5min)}')

print(f'\nFilas 5-min disponibles (GTI y potencia cruzadas): {len(df_5min)}')

# --- Temperatura de módulo y factor de corrección a 25 °C ---
df_5min['T_amb'] = temp_amb.reindex(df_5min.index)

# Igual que en implementar_analisis_PR_real.py: se descartan los instantes con
# GTI > 0 y temperatura faltante, para que PR STC y PR 25 °C se calculen sobre
# exactamente los mismos instantes.
mask_excluir = (df_5min['GTI_prom'] > 0) & df_5min['T_amb'].isna()
print(f'[!] Excluyendo {mask_excluir.sum()} de {len(df_5min)} registros con '
      f'GTI > 0 y temperatura faltante '
      f'({100 * mask_excluir.sum() / len(df_5min):.2f} %)')
df_5min = df_5min[~mask_excluir]

df_5min['T_mod'] = simular_temp_cell(df_5min['GTI_prom'],
                                     df_5min['T_amb'],
                                     tipo_modulo='555')
# De noche (GTI = 0) la temperatura puede ser NaN; ahí la energía teórica es 0,
# así que se usa factor 1.0.
df_5min['C_k25'] = (1.0 + GAMMA * (df_5min['T_mod'] - 25.0)).fillna(1.0)

df_5min['e_medida_kwh'] = df_5min['P_med'] * DT_HORAS
df_5min['irradiacion_kwh_m2'] = (df_5min['GTI_prom'] / G_STC) * DT_HORAS
df_5min['e_teorica_25c_kwh'] = (df_5min['irradiacion_kwh_m2'] * P_STC *
                                df_5min['C_k25'])
df_5min['hora'] = df_5min.index.floor('h')

# ============================================================
# AGREGACIÓN A NIVEL HORARIO
# ============================================================
agregado_hora = df_5min.groupby('hora').agg(
    e_medida_kwh=('e_medida_kwh', 'sum'),
    irradiacion_kwh_m2=('irradiacion_kwh_m2', 'sum'),
    e_teorica_25c_kwh=('e_teorica_25c_kwh', 'sum'),
    n_muestras=('e_medida_kwh', 'count'),
)
agregado_hora['e_teorica_kwh'] = agregado_hora['irradiacion_kwh_m2'] * P_STC
agregado_hora['pr_hora'] = (agregado_hora['e_medida_kwh'] /
                            agregado_hora['e_teorica_kwh']) * 100.0
agregado_hora['pr_hora_25c'] = (agregado_hora['e_medida_kwh'] /
                                agregado_hora['e_teorica_25c_kwh']) * 100.0

# Cruzamos con la clasificación (inner join: solo horas que tienen categoria asignada,
# es decir, las que ya pasaron el filtro de completitud y el criterio de altura solar)
df_pr = agregado_hora.join(df_clasif['categoria'], how='inner')

print(f'\nHoras cruzadas con clasificación: {len(df_pr)}')
print(f'Horas de clasificación sin datos de PR (chequear huecos): '
      f'{len(df_clasif) - len(df_pr)}')

# ============================================================
# TABLA 1: PR agregado por categoría (suma de energías, no promedio de PR por hora)
# Excluimos 'excluido_sesgor_sensor' de la tabla principal, ya que no es un
# regimen climatico real sino una marca de calidad de dato.
# ============================================================
ORDEN_CATEGORIAS_PRINCIPAL = [
    'cielo_claro', 'cielo_cubierto', 'nubosidad_variable',
    'alta_variabilidad_espacial'
]


# 1. Crear una función o diccionario para mapear los meses a las estaciones
def clasificar_estacion(mes):
    if mes in [12, 1, 2]:
        return 'Verano'
    elif mes in [3, 4, 5]:
        return 'Otoño'  # o 'Primavera' según tu región/necesidad
    elif mes in [6, 7, 8]:
        return 'Invierno'
    elif mes in [9, 10, 11]:
        return 'Primavera'  # o 'Otoño'


# 2. Crear una nueva columna 'estacion' aplicando la función al mes del índice
df_clasif['estacion'] = df_clasif.index.month.map(clasificar_estacion)

# 3. Contar la cantidad de registros por estación y categoría
conteo_estaciones = pd.crosstab(df_clasif['estacion'], df_clasif['categoria'])

# (Opcional) Reordenar las columnas según tu ORDEN_CATEGORIAS_PRINCIPAL
conteo_estaciones = conteo_estaciones.reindex(
    columns=ORDEN_CATEGORIAS_PRINCIPAL).fillna(0)

print(conteo_estaciones)

df_pr_principal = df_pr[df_pr['categoria'].isin(ORDEN_CATEGORIAS_PRINCIPAL)]

tabla_pr = df_pr_principal.groupby('categoria').agg(
    n_horas=('pr_hora', 'count'),
    e_medida_total_kwh=('e_medida_kwh', 'sum'),
    e_teorica_total_kwh=('e_teorica_kwh', 'sum'),
    e_teorica_25c_total_kwh=('e_teorica_25c_kwh', 'sum'),
)
tabla_pr = tabla_pr.reindex(ORDEN_CATEGORIAS_PRINCIPAL)
tabla_pr.index = [
    'Cielo claro', 'Cielo cubierto', 'Nubosidad variable',
    'Alta variabilidad espacial'
]
tabla_pr['PR_%'] = (tabla_pr['e_medida_total_kwh'] /
                    tabla_pr['e_teorica_total_kwh']) * 100.0
tabla_pr['PR_25C_%'] = (tabla_pr['e_medida_total_kwh'] /
                        tabla_pr['e_teorica_25c_total_kwh']) * 100.0

# PR global (todas las horas principales juntas), para referencia
pr_global = (df_pr_principal['e_medida_kwh'].sum() /
             df_pr_principal['e_teorica_kwh'].sum()) * 100.0
pr_global_25c = (df_pr_principal['e_medida_kwh'].sum() /
                 df_pr_principal['e_teorica_25c_kwh'].sum()) * 100.0

print('\n=== TABLA 1: PR agregado por categoría ===')
print(tabla_pr[[
    'n_horas', 'e_medida_total_kwh', 'e_teorica_total_kwh',
    'e_teorica_25c_total_kwh', 'PR_%', 'PR_25C_%'
]])
print(f'\nPR global (categorías principales): {pr_global:.2f}%')
print(f'PR global 25 °C (categorías principales): {pr_global_25c:.2f}%')

# Reporte aparte de la categoria excluida (diagnostico, no para conclusiones principales)
df_excluido = df_pr[df_pr['categoria'] == 'excluido_sesgo_sensor']
if len(df_excluido) > 0:
    pr_excluido = (df_excluido['e_medida_kwh'].sum() /
                   df_excluido['e_teorica_kwh'].sum()) * 100.0
    print(
        f'\n(diagnostico) PR en horas "excluido_sesgo_sensor" (n={len(df_excluido)}): {pr_excluido:.2f}%'
    )
    print(
        '(no se incluye en la tabla principal por ser una marca de calidad de dato, no un regimen climatico)'
    )

# ============================================================
# GRAFICO 1: barras de PR agregado por categoría
# ============================================================
import textwrap

fs = 15
plt.rcParams.update({
    'font.size': fs,
    'axes.labelsize': fs + 2,
    'xtick.labelsize': fs,
    'ytick.labelsize': fs,
    'legend.fontsize': fs,
})

fig1, ax1 = plt.subplots(figsize=(10, 4))


def partir_en_dos(nombre):
    # "Cielo claro" -> "Cielo\nclaro"
    # "Alta variabilidad espacial" -> "Alta variabilidad\nespacial"
    return '\n'.join(str(nombre).rsplit(' ', 1))


ancho = 0.35
x = np.arange(len(tabla_pr))
etiquetas = [partir_en_dos(cat) for cat in tabla_pr.index]

# Sin color explícito: ciclo de colores por defecto de matplotlib
for desplazamiento, col, label in [(-ancho / 2, 'PR_%', 'PR (STC)'),
                                   (ancho / 2, 'PR_25C_%', 'PR (25 °C)')]:
    ax1.bar(x + desplazamiento, tabla_pr[col], width=ancho, label=label,
            zorder=2)
    for xi, v in zip(x + desplazamiento, tabla_pr[col]):
        ax1.text(xi, v - 1.5, f'{v:.1f}', ha='center', va='top',
                 color='white', zorder=4)

ax1.set_xticks(x)
ax1.set_xticklabels(etiquetas)
ax1.tick_params(axis='x', length=0)

ax1.axhline(pr_global,
            color='red',
            linestyle='--',
            linewidth=1,
            label=f'PR global (STC): {pr_global:.1f}%',
            zorder=3)
ax1.axhline(pr_global_25c,
            color='red',
            linestyle=':',
            linewidth=1,
            label=f'PR global (25 °C): {pr_global_25c:.1f}%',
            zorder=3)

ax1.set_ylabel('PR (%)')
ax1.set_ylim(bottom=20)
ax1.set_axisbelow(True)
ax1.grid(alpha=0.3, axis='y', linewidth=0.6)
ax1.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0),
           ncol=2)

plt.tight_layout()
plt.show()

# ============================================================
# GRAFICO 2: distribución de PR por hora dentro de cada categoría (boxplot)
# Complementa el grafico 1: la tabla anterior da un unico numero robusto,
# esto muestra la dispersión hora a hora.
# ============================================================
fig2, ax2 = plt.subplots(figsize=(10, 6))
datos_boxplot = [
    df_pr_principal.loc[df_pr_principal['categoria'] == cat, 'pr_hora'].values
    for cat in ORDEN_CATEGORIAS_PRINCIPAL
]
ax2.boxplot(datos_boxplot, labels=ORDEN_CATEGORIAS_PRINCIPAL, showfliers=False)
ax2.axhline(pr_global,
            color='red',
            linestyle='--',
            linewidth=1,
            label=f'PR global: {pr_global:.1f}%')
ax2.set_ylabel('PR por hora (%)')
ax2.set_title('Distribución de PR horario, por categoría de nubosidad')
ax2.legend()
ax2.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# df_pr queda disponible con: hora, e_medida_kwh, irradiacion_kwh_m2, e_teorica_kwh,
# pr_hora, categoria -- util para analisis adicionales
