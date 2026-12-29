import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import os
import re
import pandas as pd

# =============================================================================
# 1. CARGA DE ARCHIVOS Y CONFIGURACIÓN DE RUTAS
# =============================================================================
# Carpeta con la matriz de métricas del análisis 1b
DIRECTORIO_ACTUAL = rutas.RESULTADOS / "escenarios" / "analisis_1b"

# Permite detectar el CSV automáticamente dentro de la carpeta (ej: resumen_metrics_analisis_1b.csv)
archivos_csv = [
    f
    for f in os.listdir(DIRECTORIO_ACTUAL)
    if f.startswith("resumen_metrics")
    and f.endswith(".csv")
    and not f.endswith("_promediado.csv")
]

if not archivos_csv:
    raise FileNotFoundError(
        "No se encontró ningún archivo 'resumen_metrics_*.csv' en la carpeta actual."
    )

archivo_entrada = os.path.join(DIRECTORIO_ACTUAL, archivos_csv[0])
nombre_base_salida = os.path.splitext(archivos_csv[0])[0] + "_promediado.csv"
archivo_salida = os.path.join(DIRECTORIO_ACTUAL, nombre_base_salida)

df = pd.read_csv(archivo_entrada)


# =============================================================================
# 2. PROCESAMIENTO Y AGRUPACIÓN
# =============================================================================
# Remueve la semilla del nombre del escenario (ej: "_s0", "_s1" -> "")
def quitar_semilla(nombre_escenario):
    return re.sub(r"_s\d+$", "", str(nombre_escenario))


df["Escenario_Base"] = df["Escenario"].apply(quitar_semilla)

# Agrupación por el escenario base y cálculo del promedio de las semillas
df_resumido = (
    df.groupby("Escenario_Base", as_index=False)
    .agg(
        {
            "PR_Estandar_Pct": "mean",
            "PR_25C_Corregido_Pct": "mean",
        }
    )
    .rename(
        columns={
            "Escenario_Base": "Escenario",
            "PR_Estandar_Pct": "PR_Estandar_Promedio_Pct",
            "PR_25C_Corregido_Pct": "PR_25C_Corregido_Promedio_Pct",
        }
    )
)

# Redondeo de los resultados a 2 decimales
df_resumido["PR_Estandar_Promedio_Pct"] = df_resumido["PR_Estandar_Promedio_Pct"].round(
    2
)
df_resumido["PR_25C_Corregido_Promedio_Pct"] = df_resumido[
    "PR_25C_Corregido_Promedio_Pct"
].round(2)

# =============================================================================
# 3. EXPORTACIÓN DEL CSV RESUMIDO
# =============================================================================
df_resumido.to_csv(archivo_salida, index=False)
print(f"[ÉXITO] CSV resumido guardado correctamente en:\n{archivo_salida}")
