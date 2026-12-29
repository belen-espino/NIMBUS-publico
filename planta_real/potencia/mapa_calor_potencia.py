#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mapa_calor_04a.py
=================
Genera dos mapas de calor (hora del día vs. fecha) de la potencia de la suma de
inversores a partir de potencia_inversores.csv:

  1) con el promedio horario
  2) con los datos cincominutales (sin promediar)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MultipleLocator

# =============================================================================
# 1) CONFIGURACIÓN
# =============================================================================
RUTA_CSV = rutas.DATOS_PROCESADOS / "potencia_inversores.csv"
DIR_IMG = rutas.carpeta(rutas.IMAGENES / "planta_real" / "mapa_calor")
POTENCIA_INVERSOR_KW = 215.0  # potencia AC nominal por inversor (kW)
SALIDA_HORARIO = DIR_IMG / "04a_mapa_calor_promedio_horario.png"
SALIDA_5MIN = DIR_IMG / "04a_mapa_calor_cincominutal.png"

MESES_ES = [
    "Ene",
    "Feb",
    "Mar",
    "Abr",
    "May",
    "Jun",
    "Jul",
    "Ago",
    "Sep",
    "Oct",
    "Nov",
    "Dic",
]

plt.rcParams.update(
    {
        "font.size": 16,
        "axes.labelsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
    }
)


# =============================================================================
# 2) FUNCIÓN DE GRÁFICA
# =============================================================================
def mapa_calor(matriz_mw, dia_ini, dia_fin, p_max_mw, etiqueta_cbar, ruta_salida):
    """
    matriz_mw: array (filas = franjas del día, columnas = días), en MW.
    dia_ini, dia_fin: primer y último día (Timestamp) de la matriz.
    """
    x0 = mdates.date2num(dia_ini)
    x1 = mdates.date2num(dia_fin) + 1  # el último día ocupa hasta su fin

    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(
        matriz_mw,
        origin="lower",
        aspect="auto",
        cmap="magma",
        vmin=0,
        vmax=p_max_mw,
        extent=[x0, x1, 0, 24],
        interpolation="nearest",
    )

    # Eje Y: hora del día, cada 2 h, de 04:00 (abajo) a 21:00 (arriba)
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, pos: f"{int(round(v)):02d}:00")
    )
    ax.set_ylim(4, 21)
    ax.set_ylabel("Hora del día")

    # Eje X: trimestral (Ene, Abr, Jul, Oct) con el año en una segunda línea
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))

    def _fmt_fecha(x, pos=None):
        dt = mdates.num2date(x)
        return f"{MESES_ES[dt.month - 1]}\n{dt.year}"

    ax.xaxis.set_major_formatter(FuncFormatter(_fmt_fecha))
    ax.grid(False)

    fig.colorbar(im, ax=ax, label=etiqueta_cbar, pad=0.01)
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=150, bbox_inches="tight")
    print(f"Figura guardada en: {ruta_salida}")
    return fig


# =============================================================================
# 3) CARGA DEL CSV
# =============================================================================
if not RUTA_CSV.exists():
    sys.exit(f"ERROR: no encontré '{RUTA_CSV}'.")
ruta_csv = RUTA_CSV
print(f"Leyendo {ruta_csv} ...")

inv = pd.read_csv(ruta_csv, parse_dates=["Fecha"]).set_index("Fecha")
inv = inv[~inv.index.duplicated()].sort_index().astype(float)
n_inv = inv.shape[1]

# Resolución temporal, la más frecuente entre registros
paso = inv.index.to_series().diff().mode().iloc[0]
paso_min = int(round(paso.total_seconds() / 60))

# Potencia de la planta [kW]: promedio de los inversores que reportan x cantidad
# total (así un inversor sin dato no hunde la suma)
p_planta = inv.mean(axis=1) * n_inv

# La marca de tiempo es el FIN del intervalo (el primer dato es 00:05), así que
# se corre al inicio: cada día queda con exactamente 24 h / paso registros.
p_planta.index = p_planta.index - paso

dia_ini = p_planta.index.min().normalize()
dia_fin = p_planta.index.max().normalize()
n_dias = (dia_fin - dia_ini).days + 1
p_max_mw = n_inv * POTENCIA_INVERSOR_KW / 1000

print(
    f"  {n_inv} inversores | paso {paso_min} min | "
    f"{p_planta.index.min()} -> {p_planta.index.max()} | {n_dias} días"
)

# =============================================================================
# 4) MAPA DE CALOR CON EL PROMEDIO HORARIO
# =============================================================================
p_hora = p_planta.resample("1h").mean()
grilla_h = pd.date_range(
    dia_ini, dia_fin + pd.Timedelta(days=1), freq="1h", inclusive="left"
)
mat_hora = (p_hora.reindex(grilla_h).to_numpy() / 1000).reshape(n_dias, 24).T

mapa_calor(
    mat_hora,
    dia_ini,
    dia_fin,
    p_max_mw,
    "Potencia media horaria (MW)",
    SALIDA_HORARIO,
)

# =============================================================================
# 5) MAPA DE CALOR CON LOS DATOS CINCOMINUTALES
# =============================================================================
por_dia = int(round(24 * 60 / paso_min))
grilla_5 = pd.date_range(
    dia_ini, dia_fin + pd.Timedelta(days=1), freq=paso, inclusive="left"
)
mat_5min = (p_planta.reindex(grilla_5).to_numpy() / 1000).reshape(n_dias, por_dia).T

mapa_calor(
    mat_5min,
    dia_ini,
    dia_fin,
    p_max_mw,
    f"Potencia cada {paso_min} min (MW)",
    SALIDA_5MIN,
)

plt.show()
