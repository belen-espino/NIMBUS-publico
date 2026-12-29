import matplotlib.pyplot as plt
import pandas as pd

# Definición de datos
data = {
    "Mes": [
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
    ],
    "PR": [
        0.733,
        0.814,
        0.824,
        0.857,
        0.879,
        0.842,
        0.890,
        0.841,
        0.864,
        0.833,
        0.780,
        0.798,
    ],
}

df = pd.DataFrame(data)


fs = -2
# Configuración global de estilos (ubicada al inicio)
plt.rcParams.update(
    {
        "font.size": 13 + fs,
        "axes.labelsize": 15 + fs,
        "xtick.labelsize": 13 + fs,
        "ytick.labelsize": 13 + fs,
        "legend.fontsize": 13 + fs,
    }
)

# Creación de la figura
plt.figure(figsize=(8, 4))
bars = plt.bar(df["Mes"], df["PR"] * 100, edgecolor="black")

# Personalización de ejes y límites
plt.xlabel("Mes")
plt.ylabel("PR (%)")
plt.xticks(rotation=45)
plt.ylim(40, 100)  # Límite ajustado de 40 a 100
plt.grid(axis="y", linestyle="--", alpha=0.7)

# Etiquetas sobre las barras
for bar in bars:
    yval = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2.0,
        yval + 1.0,
        f"{yval:.1f}",
        ha="center",
        va="bottom",
        fontsize=12,
    )

plt.tight_layout()
plt.show()
