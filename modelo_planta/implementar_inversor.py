import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import matplotlib.pyplot as plt
import pandas as pd
from modelo_planta.inversor_completo import inversor
from modelo_planta.inversor_completo import CONFIG_PLANTA
from recurso_solar.modelo_gti import modelar_gti
from recurso_solar.utils.utils_general import calcular_metricas

# =============================================================================
# 1. CONFIGURACIÓN DE PARÁMETROS Y RUTAS DE ACCESO
# =============================================================================
etiqueta_inv = "1-01"  # Identificador del inversor bajo estudio
ruta_ghi = rutas.DATOS_PROCESADOS / "Promedio_GHI.csv"
ruta_temp = rutas.TEMPERATURAS
ruta_potencia = rutas.DATOS_PROCESADOS / "potencia_inversores.csv"
ruta_eliminados = rutas.DATOS_PROCESADOS / "eliminados_bandas.csv"

# Carga del registro de marcas de tiempo a descartar
df_eliminados = pd.read_csv(ruta_eliminados, index_col=0)
idx_eliminados = pd.to_datetime(df_eliminados.index)

# =============================================================================
# 2. CARGA Y PREPROCESAMIENTO DE SERIES TEMPORALES
# =============================================================================
# Importación de irradiancia global horizontal (GHI)
# ghi = pd.read_csv(ruta_ghi, index_col=0)
ghi = pd.read_csv(
    ruta_ghi, sep=";", decimal=",", index_col=0, parse_dates=True, dayfirst=True
)

ghi.index = pd.to_datetime(ghi.index)

# Importación y extracción del perfil de temperatura ambiente (Meteo CT1)
df_temp = pd.read_csv(ruta_temp, index_col=0)
df_temp.index = pd.to_datetime(df_temp.index)
temp = df_temp[f"{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)"]

# Importación de la base de datos de inversores suministrada
df_pot_inversores = pd.read_csv(ruta_potencia, index_col=0)
df_pot_inversores.index = pd.to_datetime(df_pot_inversores.index)

# Exclusión global previa de instantes anómalos
ghi = ghi.drop(labels=idx_eliminados, errors="ignore")
temp = temp.drop(labels=idx_eliminados, errors="ignore")
df_pot_inversores = df_pot_inversores.drop(labels=idx_eliminados, errors="ignore")

# Búsqueda tolerante a variaciones en la etiqueta ("1-01" vs "1.01")
etiqueta_puntos = etiqueta_inv.replace("-", ".")
columnas_coincidentes = [
    c
    for c in df_pot_inversores.columns
    if (etiqueta_inv in c or etiqueta_puntos in c) and "POTENCIA ACTIVA" in c
]

if columnas_coincidentes:
    columna_buscada = columnas_coincidentes[0]
    pot_medida_inv = df_pot_inversores[columna_buscada]
else:
    raise ValueError(f"No se encontró la columna para el inversor {etiqueta_inv}")

# =============================================================================
# 3. SIMULACIÓN DEL MODELO ENERGÉTICO INDIVIDUAL
# =============================================================================
gti = modelar_gti(ghi)

pac_modelo_w, pdc, pac, extra0, extra1 = inversor(gti, temp, etiqueta_inv)
pac_modelo_kw = pac_modelo_w / 1000.0

# =============================================================================
# 4. SINCRONIZACIÓN TEMPORAL E INTERSECCIÓN DE REGISTROS
# =============================================================================
idx = pot_medida_inv.index.intersection(pac_modelo_kw.index)
idx = idx.difference(idx_eliminados)

ghi_intersec = ghi.loc[idx]
gti_intersec = gti.loc[idx]
pot_medida_filtrada = pot_medida_inv.loc[idx]
pac_modelo_filtrada = pac_modelo_kw.loc[idx]

# Cálculo de métricas estadísticas individuales
metricas_inversor = calcular_metricas(pot_medida_filtrada, pac_modelo_filtrada)

# =============================================================================
# 5. VISUALIZACIÓN GRÁFICA Y ANÁLISIS DE CORRELACIÓN
# =============================================================================
# Gráfico 1: Evolución temporal de variables y comparación del modelo vs. medida
fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, sharex=True, figsize=(10, 8))

# Subplot Superior: Curvas de potencia activa AC en el inversor
ax1.plot(
    idx,
    pot_medida_filtrada,
    label=f"Medida Inv {etiqueta_inv}",
    color="tab:blue",
    alpha=0.8,
)
ax1.plot(
    idx,
    pac_modelo_filtrada,
    label=f"Modelo Inv {etiqueta_inv}",
    color="tab:orange",
    linestyle="--",
)
ax1.set_ylabel("Potencia Activa (kW)")
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend(loc="upper right")
ax1.set_title(f"Evaluación del Comportamiento Energético - Inversor {etiqueta_inv}")

# Subplot Inferior: Perfil de Irradiancia de entrada
columna_ghi = ghi_intersec.columns[0]
ax2.plot(idx, ghi_intersec[columna_ghi], label="GHI", color="tab:green")
ax2.plot(idx, gti_intersec, label="GTI", color="tab:orange")
ax2.set_xlabel("Fecha / Hora")
ax2.set_ylabel("Irradiancia ($W/m^2$)")
ax2.grid(True, linestyle=":", alpha=0.6)
ax2.legend(loc="upper right")

plt.tight_layout()

# Gráfico 2: Diagrama de dispersión (Scatter Plot) para el análisis de residuos
plt.figure(figsize=(6, 6))
plt.scatter(pot_medida_filtrada, pac_modelo_filtrada, s=4, color="darkblue", alpha=0.5)

# Línea de referencia ideal de identidad (Y = X)
lims = [
    min(pot_medida_filtrada.min(), pac_modelo_filtrada.min()),
    max(pot_medida_filtrada.max(), pac_modelo_filtrada.max()),
]
plt.plot(lims, lims, "r--", alpha=0.75, zorder=3, label="Línea de Identidad (1:1)")
plt.xlabel("Potencia Activa Medida [kW]")
plt.ylabel("Potencia Activa Modelada [kW]")
plt.title(f"Diagrama de Dispersión - Inversor {etiqueta_inv}")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="upper left")
plt.show()

# =============================================================================
# 6. RESUMEN DE MÉTRICAS EN CONSOLA
# =============================================================================
print("\n=======================================================")
print(f"MÉTRICAS INDIVIDUALES - INVERSOR {etiqueta_inv}")
print("=======================================================")
print(metricas_inversor.round(3))


MODULOS_POR_STRING = 36


def calcular_potencia_dc(config):
    potencia_total_w = 0
    potencia_ct1_w = 0
    potencia_ct2_w = 0

    for inv, datos in config.items():
        p_mod = float(datos["tipo_modulo"])
        p_inversor_w = datos["n_str"] * MODULOS_POR_STRING * p_mod

        potencia_total_w += p_inversor_w

        if inv.startswith("1-"):
            potencia_ct1_w += p_inversor_w
        elif inv.startswith("2-"):
            potencia_ct2_w += p_inversor_w

    return {
        "P_total_kW": potencia_total_w / 1000,
        "P_total_MW": potencia_total_w / 1e6,
        "P_CT1_kW": potencia_ct1_w / 1000,
        "P_CT2_kW": potencia_ct2_w / 1000,
    }


# Ejecución de la función
resultados = calcular_potencia_dc(CONFIG_PLANTA)

print(f"Potencia DC CT1: {resultados['P_CT1_kW']:.2f} kWp")
print(f"Potencia DC CT2: {resultados['P_CT2_kW']:.2f} kWp")
print(f"Potencia Total DC: {resultados['P_total_kW']:.2f} kWp")
print(f"Potencia Total DC: {resultados['P_total_MW']:.4f} MWp")
