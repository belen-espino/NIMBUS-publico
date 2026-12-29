import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import os
from io import StringIO

import matplotlib.pyplot as plt
import pandas as pd

# =============================================================================
# CONFIGURACIÓN: lee las métricas de resultados/planta_real/pr y guarda las
# figuras en imagenes/planta_real/pr
# =============================================================================
DIR_RES = rutas.RESULTADOS / "planta_real" / "pr"
DIR_IMG = rutas.carpeta(rutas.IMAGENES / "planta_real" / "pr")

# --- Lista de archivos a procesar: (ruta_csv, sufijo_para_nombres_de_salida) ---
ARCHIVOS_A_PROCESAR = [
    ("metricas_pr_mensual_y_estacional.csv", ""),
    ("metricas_pr_mensual_y_estacional_ajuste.csv", "_ajuste"),
]

# --- Tamaños por defecto de las figuras ---
plt.rcParams.update(
    {
        "font.size": 13,
        "axes.labelsize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 13,
    }
)

# --- Colores: se toman del ciclo por defecto de matplotlib (C0, C1, C2, ...) ---
COLOR_ERROR = "C0"  # azul
COLOR_DESVIO_POSITIVO = "C2"  # verde
COLOR_DESVIO_NEGATIVO = "C3"  # rojo


def leer_bloque_mensual(ruta_csv):
    """
    Lee el CSV combinado (bloque mensual + bloque estacional) y devuelve
    únicamente el DataFrame correspondiente al resumen mensual, ordenado
    cronológicamente.
    """
    with open(ruta_csv, "r", encoding="utf-8") as f:
        lineas = f.readlines()

    inicio_mensual = None
    fin_mensual = None
    for i, linea in enumerate(lineas):
        if "RESUMEN DE PERFORMANCE RATIO MENSUAL" in linea:
            inicio_mensual = i + 1
        elif (
            "RESUMEN DE PERFORMANCE RATIO ESTACIONAL" in linea
            and inicio_mensual is not None
        ):
            fin_mensual = i
            break

    if fin_mensual is None:
        fin_mensual = len(lineas)

    bloque_mensual = "".join(lineas[inicio_mensual:fin_mensual])

    df = pd.read_csv(StringIO(bloque_mensual))
    df = df.dropna(how="all")

    df["Periodo"] = df["Periodo"].astype(str)
    df = df.sort_values("Periodo").reset_index(drop=True)
    return df


def graficar_error_relativo(df_mensual, carpeta_salida, sufijo):
    fig, ax = plt.subplots(figsize=(12, 5.5))

    ax.bar(df_mensual["Periodo"], df_mensual["rRMSD"], color=COLOR_ERROR)

    ax.set_ylabel("Error relativo, rRMSD (%)")
    # ax.set_title("Evolución mensual del error relativo...")
    ax.set_xticks(range(len(df_mensual["Periodo"])))
    ax.set_xticklabels(df_mensual["Periodo"], rotation=45, ha="right")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    fig.tight_layout()
    nombre_archivo = f"error_relativo_mensual{sufijo}.png"
    ruta_fig = os.path.join(carpeta_salida, nombre_archivo)
    fig.savefig(ruta_fig, dpi=300)
    plt.close(fig)
    print(f"[INFO] Gráfico de error relativo (rRMSD) mensual guardado en: {ruta_fig}")


def graficar_desvio_relativo(df_mensual, carpeta_salida, sufijo):
    fig, ax = plt.subplots(figsize=(12, 5.5))

    colores = [
        COLOR_DESVIO_POSITIVO if v >= 0 else COLOR_DESVIO_NEGATIVO
        for v in df_mensual["rMBD"]
    ]
    ax.bar(df_mensual["Periodo"], df_mensual["rMBD"], color=colores)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Desvío relativo, rMBD (%)")
    # ax.set_title("Evolución mensual del desvío relativo...")
    ax.set_xticks(range(len(df_mensual["Periodo"])))
    ax.set_xticklabels(df_mensual["Periodo"], rotation=45, ha="right")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    fig.tight_layout()
    nombre_archivo = f"desvio_relativo_mensual{sufijo}.png"
    ruta_fig = os.path.join(carpeta_salida, nombre_archivo)
    fig.savefig(ruta_fig, dpi=300)
    plt.close(fig)
    print(f"[INFO] Gráfico de desvío relativo (rMBD) mensual guardado en: {ruta_fig}")


# =============================================================================
# PROCESAMIENTO DE TODOS LOS ARCHIVOS DE LA LISTA
# =============================================================================
for nombre_csv, sufijo in ARCHIVOS_A_PROCESAR:
    ruta_csv = os.path.join(DIR_RES, nombre_csv)

    if not os.path.exists(ruta_csv):
        print(f"[ADVERTENCIA] No se encontró el archivo: {ruta_csv} — se omite.")
        continue

    print(f"\n[INFO] Procesando: {nombre_csv}")
    df_mensual = leer_bloque_mensual(ruta_csv)

    graficar_error_relativo(df_mensual, DIR_IMG, sufijo)
    graficar_desvio_relativo(df_mensual, DIR_IMG, sufijo)
