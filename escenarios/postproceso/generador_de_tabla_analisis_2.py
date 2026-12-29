import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import os
import re
import pandas as pd

# =============================================================================
# 1. CARGA DE LA MATRIZ DE RESULTADOS (RUTA DINÁMICA)
# =============================================================================
# Carpeta con la matriz de métricas del análisis 2
DIRECTORIO_ACTUAL = rutas.RESULTADOS / "escenarios" / "analisis_2"
print(DIRECTORIO_ACTUAL)

# Búsqueda automática del archivo CSV de métricas en la carpeta actual
archivos_csv = [
    f
    for f in os.listdir(DIRECTORIO_ACTUAL)
    if f.startswith("resumen_metrics")
    and f.endswith(".csv")
    and not f.endswith("_tabla_resumen.csv")
]

if not archivos_csv:
    raise FileNotFoundError(
        "No se encontró ningún archivo 'resumen_metrics_*.csv' en la carpeta actual."
    )

archivo_entrada = os.path.join(DIRECTORIO_ACTUAL, archivos_csv[0])
archivo_salida = os.path.join(DIRECTORIO_ACTUAL, "tabla_resumen_PR_escenarios.csv")

df = pd.read_csv(archivo_entrada)


# =============================================================================
# 2. PROCESAMIENTO Y PARSEO DE ESCENARIOS
# =============================================================================
def procesar_nombre_escenario(nombre):
    # Detección del tipo de escenario (e0, e3, e4, etc.)
    escenario_match = re.search(r"(e\d+)", str(nombre), re.IGNORECASE)
    tipo_escenario = escenario_match.group(1).lower() if escenario_match else ""

    # Si es e0, se conserva el nombre completo tal cual
    if tipo_escenario == "e0":
        return str(nombre)

    # Si es e3, e4 u otro escenario con semillas, se remueve el sufijo _sX
    return re.sub(r"_s\d+$", "", str(nombre))


df["Escenario_Agrupado"] = df["Escenario"].apply(procesar_nombre_escenario)

# =============================================================================
# 3. CONSTRUCCIÓN DE LA TABLA CONSOLIDADA
# =============================================================================
# Agrupación por el nombre de escenario filtrado
df_resumen = (
    df.groupby("Escenario_Agrupado", as_index=False)
    .agg(
        {
            "PR_Estandar_Pct": "mean",
            "PR_25C_Corregido_Pct": "mean",
        }
    )
    .rename(
        columns={
            "Escenario_Agrupado": "Escenario",
            "PR_Estandar_Pct": "PR_Estandar_Pct",
            "PR_25C_Corregido_Pct": "PR_25C_Corregido_Pct",
        }
    )
)

# Redondeo de los indicadores a dos decimales
df_resumen["PR_Estandar_Pct"] = df_resumen["PR_Estandar_Pct"].round(2)
df_resumen["PR_25C_Corregido_Pct"] = df_resumen["PR_25C_Corregido_Pct"].round(2)

# Ordenamiento de filas manteniendo escenarios e0 al inicio
df_resumen = df_resumen.sort_values(by="Escenario").reset_index(drop=True)

# =============================================================================
# 4. EXPORTACIÓN DE LA TABLA RESULTANTE
# =============================================================================
df_resumen.to_csv(archivo_salida, index=False)
print(f"[ÉXITO] Tabla de resumen generada correctamente en:\n{archivo_salida}")


# =============================================================================
# 5. GRÁFICO: PR POR ESTACIÓN Y ESCENARIO (e0 vs e3 vs e4)
# =============================================================================
import matplotlib.pyplot as plt
import numpy as np

DIAS_ESTACION = {
    "2024-07-18": "Invierno",
    "2025-04-14": "Otoño",
    "2024-10-13": "Primavera",
    "2025-01-13": "Verano",
}
ORDEN_ESTACIONES = ["Invierno", "Otoño", "Primavera", "Verano"]


def extraer_tipo_y_estacion(nombre):
    tipo = re.search(r"(e\d+)", str(nombre), re.IGNORECASE).group(1).lower()
    estacion = next(
        (est for fecha, est in DIAS_ESTACION.items() if fecha in str(nombre)),
        None,
    )
    return tipo, estacion


df_resumen[["Tipo_Escenario", "Estacion"]] = df_resumen["Escenario"].apply(
    lambda n: pd.Series(extraer_tipo_y_estacion(n))
)

pivot = (
    df_resumen.dropna(subset=["Estacion"])
    .pivot(index="Estacion", columns="Tipo_Escenario", values="PR_Estandar_Pct")
    .reindex(ORDEN_ESTACIONES)
)

escenarios_plot = [e for e in ["e0", "e3", "e4"] if e in pivot.columns]
colores = {"e0": "#9CA3AF", "e3": "#2E86AB", "e4": "#C0392B"}
etiquetas = {
    "e0": "Cielo despejado (e0)",
    "e3": "Nubes dispersas (e3)",
    "e4": "Nubes + realces (e4)",
}

x = np.arange(len(pivot.index))
ancho = 0.8 / len(escenarios_plot)

fig, ax = plt.subplots(figsize=(7, 4.5))
for i, esc in enumerate(escenarios_plot):
    ax.bar(
        x + (i - (len(escenarios_plot) - 1) / 2) * ancho,
        pivot[esc],
        width=ancho,
        label=etiquetas[esc],
        color=colores[esc],
    )

ax.set_xticks(x)
ax.set_xticklabels(pivot.index)
ax.set_ylabel("PR [%]")
ax.set_ylim(60, 95)
# ax.set_title("Performance Ratio por estación y escenario")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
ruta_figura = os.path.join(
    rutas.carpeta(rutas.IMAGENES / "escenarios" / "analisis_2"),
    "figura_PR_escenarios_estaciones.png",
)
fig.savefig(ruta_figura, dpi=150)
print(f"[ÉXITO] Figura generada en:\n{ruta_figura}")
