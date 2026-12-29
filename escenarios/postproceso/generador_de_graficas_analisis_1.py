import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import os
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# =============================================================================
# 1. CARGA DE LA MATRIZ DE RESULTADOS (resultados/escenarios/analisis_1)
# =============================================================================
DIR_RES = rutas.RESULTADOS / "escenarios" / "analisis_1"
DIR_IMG = rutas.carpeta(rutas.IMAGENES / "escenarios" / "analisis_1")

archivo_matriz = os.path.join(DIR_RES, "resumen_metrics_analisis_1.csv")

if not os.path.exists(archivo_matriz):
    raise FileNotFoundError(
        f"No se encontró la matriz de resultados en: {archivo_matriz}"
    )

df = pd.read_csv(archivo_matriz)


# =============================================================================
# 2. PARSEO DE NOMENCLATURA DE ESCENARIOS (REGEX)
# =============================================================================
def parsear_escenario(nombre):
    escenario_match = re.search(r"(e\d+)", nombre, re.IGNORECASE)
    estacion_match = re.search(
        r"(verano|invierno|otonio|otono|primavera)", nombre, re.IGNORECASE
    )
    fraccion_match = re.search(r"f(\d+)", nombre, re.IGNORECASE)
    semilla_match = re.search(r"s(\d+)", nombre, re.IGNORECASE)

    escenario = escenario_match.group(1).lower() if escenario_match else None
    estacion = estacion_match.group(1).lower() if estacion_match else None

    # Normalización del texto de otoño
    if estacion == "otono":
        estacion = "otoño"

    # Mapeo directo: f005 -> 5%, f010 -> 10%, ..., f080 -> 80%
    fraccion_pct = float(fraccion_match.group(1)) if fraccion_match else None
    semilla = int(semilla_match.group(1)) if semilla_match else None

    return pd.Series([escenario, estacion, fraccion_pct, semilla])


df[["Escenario_ID", "Estacion", "Fraccion_Nubosidad_Pct", "Semilla"]] = df[
    "Escenario"
].apply(parsear_escenario)

# =============================================================================
# 3. PROCESAMIENTO Y PROMEDIADO POR SEMILLAS
# =============================================================================
df_grouped = (
    df.groupby(["Escenario_ID", "Estacion", "Fraccion_Nubosidad_Pct"], as_index=False)
    .agg({"PR_Estandar_Pct": "mean", "PR_25C_Corregido_Pct": "mean"})
    .sort_values(by="Fraccion_Nubosidad_Pct")
)

# =============================================================================
# 4. FUNCIÓN PARA GENERAR MURALES DE GRÁFICAS (2x2)
# =============================================================================
estaciones = ["verano", "otoño", "invierno", "primavera"]
escenarios_unicos = sorted(df_grouped["Escenario_ID"].dropna().unique())


def generar_grafico_escenario(metrica, label_y, titulo_sufijo, nombre_salida):
    for esc in escenarios_unicos:
        df_esc = df_grouped[df_grouped["Escenario_ID"] == esc]

        fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
        # fig.suptitle(
        #    f"Evaluación de {titulo_sufijo} - Escenario {esc.upper()}",
        #    fontsize=14,
        #    fontweight="bold",
        # )

        axes_dict = {
            "verano": axes[0, 0],
            "otoño": axes[0, 1],
            "invierno": axes[1, 0],
            "primavera": axes[1, 1],
        }

        for est in estaciones:
            ax = axes_dict[est]
            sub_df = df_esc[df_esc["Estacion"] == est]

            if not sub_df.empty:
                ax.plot(
                    sub_df["Fraccion_Nubosidad_Pct"],
                    sub_df[metrica],
                    marker="o",
                    linestyle="-",
                    linewidth=1.8,
                    markersize=5,
                    color="#1f77b4",
                    label="PR promedio",
                )

            ax.set_title(f"Estación: {est.capitalize()}", fontsize=18)
            ax.set_xlabel("Fracción de Nubosidad [%]", fontsize=17)
            ax.set_ylabel(label_y, fontsize=17)
            ax.grid(True, linestyle="--", alpha=0.6)

            # Forzar visibilidad del eje X en todas las subgráficas (incluidas las superiores)
            ax.tick_params(axis="both", labelsize=9, labelbottom=True)

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])

        nombre_imagen = f"{nombre_salida}_{esc}.png"
        ruta_guardado = os.path.join(DIR_IMG, nombre_imagen)

        plt.savefig(ruta_guardado, dpi=300)
        plt.close()
        print(f"[INFO] Gráfico guardado en: {ruta_guardado}")


# =============================================================================
# 5. EJECUCIÓN DE GENERACIÓN DE IMÁGENES
# =============================================================================
# 1. PR Estándar
generar_grafico_escenario(
    metrica="PR_Estandar_Pct",
    label_y="PR Estándar [%]",
    titulo_sufijo="Performance Ratio Estándar",
    nombre_salida="grafico_PR_Estandar",
)

# 2. PR Corregido por Temperatura
generar_grafico_escenario(
    metrica="PR_25C_Corregido_Pct",
    label_y="PR Corregido @ 25 °C [%]",
    titulo_sufijo="Performance Ratio Corregido por Temperatura (25 °C)",
    nombre_salida="grafico_PR_Corregido_25C",
)
