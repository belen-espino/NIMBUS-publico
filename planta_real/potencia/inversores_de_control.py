import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import EMPRESA


import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pvlib import solarposition

# =============================================================================
# 0) ESTILOS DE MATPLOTLIB
# =============================================================================
fs = 4 + 1
plt.rcParams.update(
    {
        "font.size": 13 + fs,
        "axes.labelsize": 15 + fs,
        "xtick.labelsize": 13 + fs,
        "ytick.labelsize": 13 + fs,
        "legend.fontsize": 13 + fs,
    }
)

# =============================================================================
# 1) CONFIGURACIÓN
# =============================================================================
# Reportes mensuales de inversores (rutas.DATOS_CRUDOS_INVERSORES)
carpeta = rutas.DATOS_CRUDOS_INVERSORES
print(f"Usando carpeta: {carpeta}")

# Archivos a cargar (mayo 2025). Ajustá el patrón si querés más meses.
PATRON_ARCHIVOS = f"{EMPRESA}_Inversores_2025_05*"

inversores = ["1.01", "1.02", "1.25"]

# Posición solar / discriminación día-noche
LATdeg = -34.0
LONdeg = -56.0
ALTITUD_M = 50
LIM_COSZ = 0.1219
TZ = "America/Montevideo"

# =============================================================================
# 2) CARGA
# =============================================================================
archivos = [
    f
    for f in carpeta.iterdir()
    if f.suffix.lower() == ".xlsx"
    and f.match(PATRON_ARCHIVOS)
    and "disponibilidad" not in f.name.lower()
    and "strings" not in f.name.lower()
]

if not archivos:
    raise SystemExit(f"No se encontraron archivos en {carpeta} con {PATRON_ARCHIVOS}")

print(f"Archivos a cargar: {[a.name for a in archivos]}")
df_total = pd.concat([pd.read_excel(a) for a in archivos], ignore_index=True)

df_total["Fecha"] = pd.to_datetime(df_total["Fecha"], errors="coerce")
df_total = (
    df_total.dropna(subset=["Fecha"])
    .drop_duplicates(subset="Fecha")
    .sort_values("Fecha")
    .set_index("Fecha")
)


# Los nombres de columna no son consistentes (p. ej. "Inverter 1.01" vs
# "inverter 1.02"), así que se buscan sin distinguir mayúsculas.
def buscar_columna(inv):
    clave = f"inverter {inv} - potencia activa (kw)"
    for c in df_total.columns:
        if clave in c.lower():
            return c
    raise KeyError(f"No se encontró la columna del inversor {inv}")


cols_inversores = {inv: buscar_columna(inv) for inv in inversores}

# =============================================================================
# 3) DEPURACIÓN DE CÓDIGOS DE ERROR
# =============================================================================
cols = list(cols_inversores.values())
df_total[cols] = df_total[cols].replace([-99999, -9999], 0)
df_total[cols] = df_total[cols].fillna(0)
df_total[cols] = df_total[cols].clip(lower=0)

# Copia SIN filtrar (la noche queda en 0) para la figura 2
df_completo = df_total.copy()

# =============================================================================
# 4) POSICIÓN SOLAR Y FILTRADO DE NOCHE (solo para la figura 1)
# =============================================================================
fechas = df_total.index - pd.Timedelta(minutes=2, seconds=30)
fechas = fechas.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")

solar_var = solarposition.get_solarposition(fechas, LATdeg, LONdeg, ALTITUD_M)
cos_z = pd.Series(
    np.cos(np.radians(solar_var["zenith"].to_numpy())), index=df_total.index
)

df_dia = df_total.loc[cos_z >= LIM_COSZ].copy()
df_dia["Dia"] = df_dia.index.date

# =============================================================================
# 5) FIGURA 1: INV 1.01 vs INV 1.02 (10/05/2025), solo horas de sol
# =============================================================================
fecha_objetivo = pd.to_datetime("2025-05-10").date()
df_dia_sel = df_dia[df_dia["Dia"] == fecha_objetivo]

if not df_dia_sel.empty:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df_dia_sel.index, df_dia_sel[cols_inversores["1.01"]], label="INV 1.01")
    ax.plot(df_dia_sel.index, df_dia_sel[cols_inversores["1.02"]], label="INV 1.02")

    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:00"))
    ax.set_xlabel("Hora")
    ax.set_ylabel("Potencia AC (kW)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")

    # fecha una sola vez, a la derecha del eje x
    fecha = df_dia_sel.index[0].strftime("%d/%m/%Y")
    ax.annotate(
        fecha,
        xy=(1.0, -0.12),  # x=1.0 es el borde derecho del eje
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=11 + fs,
    )

    fig.tight_layout()
else:
    print(f"No se encontraron registros para la fecha {fecha_objetivo}.")

# =============================================================================
# 6) FIGURA 2: INV 1.01 vs INV 1.25 (01/05/2025 - 01/06/2025), noche en 0
# =============================================================================
df_rango_sel = df_completo.loc["2025-05-01":"2025-06-01"]

if not df_rango_sel.empty:
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(
        df_rango_sel.index,
        df_rango_sel[cols_inversores["1.01"]],
        label="INV 1.01",
        linewidth=0.8,
    )
    ax.plot(
        df_rango_sel.index,
        df_rango_sel[cols_inversores["1.25"]],
        label="INV 1.25",
        linewidth=0.8,
    )

    ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m-%d"))
    ax.set_xlabel("Tiempo")
    ax.set_ylabel("Potencia AC (kW)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper center")
    fig.tight_layout()
else:
    print("No se encontraron registros en el rango 2025-05-01 a 2025-06-01.")


# Definición de datos
data = {
    "Inversor": ["1.01", "1.06", "1.12", "1.15", "1.18", "1.25"],
    "PR": [77.62, 76.95, 80.06, 76.16, 76.67, 74.22],  # en %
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
bars = plt.bar(df["Inversor"], df["PR"], edgecolor="black")

# Personalización de ejes y límites
plt.xlabel("Inversor")
plt.ylabel(r"$PR$ (%)")
plt.ylim(40, 100)  # Mismo rango que el gráfico mensual
plt.grid(axis="y", linestyle="--", alpha=0.7)

# Etiquetas sobre las barras
for bar in bars:
    yval = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2.0,
        yval + 1.0,
        f"{yval:.2f}",
        ha="center",
        va="bottom",
        fontsize=12,
    )

plt.tight_layout()
plt.show()


plt.show()
