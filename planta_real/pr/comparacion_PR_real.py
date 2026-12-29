import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recurso_solar.utils.utils_general import calcular_metricas

# Métricas generadas por implementar_analisis_PR_real.py
DIR_RES = rutas.RESULTADOS / "planta_real" / "pr"
CSV_PATH = DIR_RES / "metricas_pr_mensual_y_estacional_ajuste.csv"

# Tamaños de las figuras (el doble del bloque por defecto 13/15)
plt.rcParams.update(
    {
        "font.size": 26,
        "axes.labelsize": 30,
        "xtick.labelsize": 26,
        "ytick.labelsize": 26,
        "legend.fontsize": 26,
    }
)

# 1. Definición de las medidas reales de la planta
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

pr_real_planta = [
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

pr_modelo_stc = pr_prom["PR_Modelo_STC_%"].values
pr_medido_stc = pr_prom["PR_Medido_STC_%"].values

# 3. Configuración del gráfico comparativo
x = np.arange(len(meses))
width = 0.33  # Ancho de las barras ensanchado

plt.figure(figsize=(21, 11))

# Las barras no llevan color explícito: se usa el ciclo de colores por defecto de
# matplotlib, en el orden en que se dibujan (azul, naranja, verde).
bars_real = plt.bar(
    x - width,
    pr_real_planta,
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

# Límite del eje Y comenzando en 50%
plt.ylim(50, 100)
plt.grid(axis="y", linestyle="--", alpha=0.7)
# Leyenda sobre el gráfico, en una fila, para que no tape los valores de las barras
plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)

# Valores rectos (rotation=0) sobre las barras
for bars in [bars_real, bars_medido, bars_modelo]:
    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + 0.8,
            f"{yval:.1f}",
            ha="center",
            va="bottom",
            rotation=90,
        )

plt.tight_layout()
plt.show()


# Cálculo de métricas estadísticas de validación

# 1. PR Medido vs PR Modelado
metricas_pr_modelo = calcular_metricas(pr_medido_stc, pr_modelo_stc)

# 2. PR Medido vs PR PVSyst
metricas_pr_pvsyst = calcular_metricas(pr_medido_stc, pr_real_planta)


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
