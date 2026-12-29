import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recurso_solar.utils.utils_general import calcular_metricas

# Definición del directorio donde se encuentra este archivo .py
# Métricas generadas por implementar_analisis_PR_real.py
DIR_RES = rutas.RESULTADOS / "planta_real" / "pr"
DIR_IMG = rutas.carpeta(rutas.IMAGENES / "planta_real" / "pr")

# Selección del CSV: True usa el modelo con el ajuste cuadrático de corrección
# (el que va en el cuerpo de la tesis); False usa el modelo sin ajuste (apéndice).
USAR_AJUSTE = False

if USAR_AJUSTE:
    CSV_PATH = DIR_RES / "metricas_pr_mensual_y_estacional_ajuste.csv"
    SUFIJO = "_ajuste"
else:
    CSV_PATH = DIR_RES / "metricas_pr_mensual_y_estacional.csv"
    SUFIJO = ""
fs = 8
# Tamaños de las figuras (el doble del bloque por defecto 13/15)
plt.rcParams.update(
    {
        "font.size": 15 + fs,
        "axes.labelsize": 18 + fs,
        "xtick.labelsize": 15 + fs,
        "ytick.labelsize": 15 + fs,
        "legend.fontsize": 15 + fs,
    }
)

# 1. Definición de las medidas de referencia (PR estimado por PVsyst)
meses = [
    "Enero",
    "Febrero",
    "Marzo",
    "Abril",
    "Mayo",
    "Junio",
    "Julio",
    "Agosto",
    "Septiembre",
    "Octubre",
    "Noviembre",
    "Diciembre",
]

pr_pvsyst = [
    73.3,
    81.4,
    82.4,
    85.7,
    87.9,
    84.2,
    89.0,
    84.1,
    86.4,
    83.3,
    78.0,
    79.8,
]

# 2. Cargar datos del modelo y medidos desde el CSV
df = pd.read_csv(CSV_PATH, comment="#")

# Filtrar registros mensuales (YYYY-MM)
df_monthly = df[df["Periodo"].str.contains(r"^\d{4}-\d{2}$", na=False)].copy()

for col in ["PR_Modelo_STC_%", "PR_Medido_STC_%"]:
    df_monthly[col] = pd.to_numeric(df_monthly[col], errors="coerce")

df_monthly["Mes_Num"] = df_monthly["Periodo"].str.split("-").str[1].astype(int)

# Promediar el modelo y el medido por mes calendario
pr_prom = (
    df_monthly.groupby("Mes_Num")[["PR_Modelo_STC_%", "PR_Medido_STC_%"]]
    .mean()
    .reset_index()
)

# Los tres vectores deben tener los 12 meses, en orden de enero a diciembre
assert len(pr_prom) == 12, "El CSV no contiene los 12 meses calendario."

pr_modelo_stc = pr_prom["PR_Modelo_STC_%"].values
pr_medido_stc = pr_prom["PR_Medido_STC_%"].values

# 3. Configuración del gráfico comparativo
x = np.arange(len(meses))
width = 0.33  # Ancho de las barras ensanchado

plt.figure(figsize=(21, 11))

# Las barras no llevan color explícito: se usa el ciclo de colores por defecto de
# matplotlib, en el orden en que se dibujan (azul, naranja, verde).
bars_pvsyst = plt.bar(
    x - width,
    pr_pvsyst,
    width,
    label="PR pvsyst",
    edgecolor="black",
)

bars_medido = plt.bar(
    x,
    pr_medido_stc,
    width,
    label="PR medido",
    edgecolor="black",
)

bars_modelo = plt.bar(
    x + width,
    pr_modelo_stc,
    width,
    label="PR modelado",
    edgecolor="black",
)

# Estilo y etiquetas
plt.xlabel("Mes")
plt.ylabel("PR (%)")
plt.xticks(x, meses, rotation=45)

# El eje llega hasta 108 para dar lugar a los valores rotados, pero las marcas
# se muestran solo hasta 100 %
plt.ylim(50, 108)
plt.yticks(np.arange(50, 101, 10))
plt.grid(axis="y", linestyle="--", alpha=0.7)
# Leyenda sobre el gráfico, en una fila, para que no tape los valores de las barras
plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)

# Valores rotados sobre las barras, con fuente más chica que el resto del gráfico
for bars in [bars_pvsyst, bars_medido, bars_modelo]:
    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + 0.8,
            f"{yval:.1f}",
            ha="center",
            va="bottom",
            rotation=90,
            fontsize=15 + fs,
        )

plt.tight_layout()
plt.savefig(
    DIR_IMG / f"pr_mensual_comparativo{SUFIJO}.png", dpi=300, bbox_inches="tight"
)
plt.show()


# Cálculo de métricas estadísticas de validación

# 1. PR Medido vs PR Modelado
metricas_pr_modelo = calcular_metricas(pr_medido_stc, pr_modelo_stc)

# 2. PR Medido vs PR PVSyst
metricas_pr_pvsyst = calcular_metricas(pr_medido_stc, np.array(pr_pvsyst))

# 3. PR Modelado vs PR PVSyst (el modelo es la referencia y PVSyst el estimado)
metricas_pr_modelo_vs_pvsyst = calcular_metricas(pr_modelo_stc, np.array(pr_pvsyst))


print("\n=======================================================")
print("MÉTRICAS PR: MEDIDO VS MODELADO")
print("=======================================================")
for k, v in metricas_pr_modelo.items():
    print(f"{k}: {v:.6f}")

print("\n=======================================================")
print("MÉTRICAS PR: MEDIDO VS PVSYST")
print("=======================================================")
for k, v in metricas_pr_pvsyst.items():
    print(f"{k}: {v:.6f}")

print("\n=======================================================")
print("MÉTRICAS PR: MODELADO VS PVSYST")
print("=======================================================")
for k, v in metricas_pr_modelo_vs_pvsyst.items():
    print(f"{k}: {v:.6f}")
