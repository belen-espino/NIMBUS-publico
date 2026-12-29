#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mapas_calor_recurso_potencia.py
===============================
Genera los mapas de calor (hora del día vs. fecha) de graficar_datos_estacion
para tres series, cada una en su resolución nativa:

  1) GHI filtrada y completada, promedio de CT1 y CT2 (10 min)
       Datos_procesados/GHI_filtrada_completada_promedio.csv
  2) Potencia activa exportada en el medidor (5 min), sin los instantes
     listados en eliminados_bandas_v3.csv
       Datos_procesados/potencia_activa_exportada.csv
  3) GTI promedio de los cuatro piranómetros (CT1/CT2, NORTE/SUR) (5 min)
       Datos_procesados/GTI_procesada_v6.csv

En las tres series se pone 0 (negro) donde cos(theta_z) < 0 (noche).
Las figuras se guardan sin título en imagenes/planta_real/mapa_calor.
"""
import sys
from pathlib import Path

sys.path.insert(0,
                str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import LATdeg, LONdeg, LATITUD_ESTACION, LONGITUD_ESTACION

import matplotlib

matplotlib.use("Agg")  # no requiere pantalla
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recurso_solar.utils.programas_Agustin.FunPy.ver_datos_graficas import (
    graficar_datos_estacion, )
from recurso_solar.utils.variables_solares import calcular_variables_solares

# =============================================================================
# 1) CONFIGURACIÓN
# =============================================================================
RUTA_GHI = rutas.DATOS_PROCESADOS / "GHI_filtrada_completada_promedio.csv"
RUTA_POTENCIA = rutas.DATOS_PROCESADOS / "potencia_activa_exportada.csv"
RUTA_ELIMINADOS = rutas.DATOS_PROCESADOS / "eliminados_bandas_v3.csv"
RUTA_GTI = rutas.DATOS_PROCESADOS / "GTI_procesada_v6.csv"

DIR_IMG = rutas.carpeta(rutas.IMAGENES / "planta_real" / "mapa_calor")

UTC = -3
MAX_GHI = 1100  # W/m2 (mismo tope que filtrado_ghi.py)
MAX_GTI = 1300  # W/m2 (mismo tope que graficas_gti.py)
MAX_POTENCIA = 10000  # kW (límite de exportación de la planta)

# graficar_datos_estacion crea la figura de 40 x 5 pulgadas; se achica a este
# tamaño antes de guardar para que la relación de aspecto sea razonable.
TAMANO_FIG = (19, 5)  # pulgadas


def leer_serie(ruta) -> pd.DataFrame:
    df = pd.read_csv(ruta, index_col=0)
    df.index = pd.to_datetime(df.index)
    return df


def coseno_cenital(indice: pd.DatetimeIndex, paso_min: float, lat: float,
                   lon: float) -> pd.Series:
    """cos(theta_z) en el centro de cada intervalo (etiqueta a la derecha)."""
    fechas = indice - pd.Timedelta(minutes=paso_min / 2)
    csz = calcular_variables_solares(lat, lon, fechas.dayofyear, fechas.hour,
                                     fechas.minute + fechas.second / 60,
                                     fechas.year, UTC)[0]
    return pd.Series(np.asarray(csz), index=indice)


def noche_en_cero(serie: pd.Series, paso_min: float, lat: float,
                  lon: float) -> pd.Series:
    serie = serie.copy()
    serie[coseno_cenital(serie.index, paso_min, lat, lon) < 0] = 0
    return serie


def graficar_y_guardar(serie: pd.Series, paso_min: float, etiqueta: str,
                       vmax: float, nombre: str) -> None:
    graficar_datos_estacion(serie, serie.index, paso_min, "", UTC, etiqueta,
                            vmax)
    fig = plt.gcf()
    fig.axes[0].set_title("")  # sin título
    fig.set_size_inches(*TAMANO_FIG)
    fig.tight_layout()
    ruta = DIR_IMG / nombre
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  -> {ruta.relative_to(rutas.RAIZ)}")


# =============================================================================
# 2) GHI PROMEDIO (10 min)
# =============================================================================
ghi = leer_serie(RUTA_GHI).iloc[:, 0]
ghi = noche_en_cero(ghi, 10, LATITUD_ESTACION, LONGITUD_ESTACION)

print("Graficando GHI filtrada completada (promedio CT1-CT2)")
graficar_y_guardar(ghi, 10, r"GHI ($W/m^2$)", MAX_GHI,
                   "mapa_calor_ghi_filtrada_completada_promedio.png")

# =============================================================================
# 3) POTENCIA ACTIVA EXPORTADA SIN ELIMINADOS (5 min)
# =============================================================================
pot = leer_serie(RUTA_POTENCIA).iloc[:, 0]
idx_eliminados = pd.to_datetime(
    pd.read_csv(RUTA_ELIMINADOS, index_col=0).index)

n_antes = pot.notna().sum()
pot = pot.drop(index=idx_eliminados, errors="ignore")
print(
    f"Graficando potencia activa exportada "
    f"({n_antes - pot.notna().sum()} datos eliminados por eliminados_bandas_v3)"
)
# Se rearma la grilla de 5 min (drop quitó filas) para poder poner la noche en 0
pot = pot.reindex(pd.date_range(pot.index[0], pot.index[-1], freq="5min"))
pot = noche_en_cero(pot, 5, LATdeg, LONdeg)
graficar_y_guardar(pot, 5, r"Potencia exportada ($kW$)", MAX_POTENCIA,
                   "mapa_calor_potencia_exportada_sin_eliminados.png")

# =============================================================================
# 4) GTI PROMEDIO DE LOS CUATRO PIRANÓMETROS (5 min)
# =============================================================================
df_gti = leer_serie(RUTA_GTI)
cols_gti = [c for c in df_gti.columns if c.startswith("GTI_")]
gti = df_gti[cols_gti].mean(axis=1)  # promedio ignorando NaN
gti = noche_en_cero(gti, 5, LATITUD_ESTACION, LONGITUD_ESTACION)

print(f"Graficando GTI promedio de {', '.join(cols_gti)}")
graficar_y_guardar(gti, 5, r"GTI ($W/m^2$)", MAX_GTI,
                   "mapa_calor_gti_promedio.png")
