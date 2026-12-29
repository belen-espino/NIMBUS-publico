"""
Genera las series de GHI de los escenarios 3 y 4 para los analisis acordados,
dejando un CSV por corrida y un manifiesto con los parametros de cada una. El
modelo de planta se corre despues, por fuera de este script, sobre cada CSV.

Analisis
--------
Nivel 1 - barrido de fraccion de nubosidad, una vez por estacion. Con el
frente hacia el este (perpendicular a las cadenas), se varia FRACCION_NUBES en
cada uno de los cuatro dias de mitad de estacion, con varias semillas por
punto. Es la curva central del trabajo: PR contra nubosidad, separada por
estacion porque la altura solar cambia cuanto recorta el inversor.

Nivel 1b - barrido de direccion del frente. Con la fraccion de nubosidad fija,
se compara el frente perpendicular a las cadenas (90 grados, el que se usa en
el resto del trabajo) contra el paralelo (0 grados), que es donde Lappalainen
et al. reportan las mayores perdidas por disparidad. Se usa el escenario 4,
que es el mas completo de los disponibles.

Nivel 2 - estacionalidad. Los cuatro dias de mitad de estacion, con la misma
fraccion de nubosidad, para separar el efecto de la altura solar del efecto de
las nubes. Incluye el escenario 0 de cada estacion como linea de base sin
nubes.

Salida
------
Los archivos quedan dentro de escenarios/analisis/, organizados por nivel:

    escenarios/analisis/nivel1_fraccion/
    escenarios/analisis/nivel1b_direccion/
    escenarios/analisis/nivel2_estacionalidad/
    escenarios/analisis/manifiesto.csv

Uso:
    python analisis_escenarios.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas


import itertools
import os

import numpy as np
import pandas as pd

import generar_escenario_2 as base
import generar_escenario_3 as e3
import generar_escenario_4 as e4

# ==========================================================================
# CONFIGURACION EDITABLE
# ==========================================================================
RUTA_ANALISIS = str(rutas.ESCENARIOS_SERIES / "analisis")
RUTA_NIVEL1 = os.path.join(RUTA_ANALISIS, "nivel1_fraccion")
RUTA_NIVEL1B = os.path.join(RUTA_ANALISIS, "nivel1b_direccion")
RUTA_NIVEL2 = os.path.join(RUTA_ANALISIS, "nivel2_estacionalidad")
RUTA_MANIFIESTO = os.path.join(RUTA_ANALISIS, "manifiesto.csv")

# Dias de cielo claro reales, mas cercanos a la mitad de cada estacion, de los
# identificados en el registro de la planta.
DIAS_ESTACION = {
    "verano": "2025-01-13",
    "otono": "2025-04-14",
    "invierno": "2024-07-18",
    "primavera": "2024-10-13",
}

# --- nivel 1: barrido de fraccion de nubosidad, por estacion ---
FRACCIONES = np.round(np.arange(0.05, 0.81, 0.05), 2)
SEMILLAS_NIVEL1 = list(range(5))  # 0..4
DIR_NIVEL1 = 90.0  # perpendicular a las cadenas

# --- nivel 1b: barrido de direccion del frente (escenario 4) ---
DIRECCIONES = [90.0, 0.0]  # perpendicular y paralelo a las cadenas
DIA_NIVEL1B = DIAS_ESTACION["verano"]  # mas horas de recorte: donde el
# mismatch tiene mas chance de notarse
FRACCION_NIVEL1B = 0.35
SEMILLAS_NIVEL1B = list(range(5))

# --- nivel 2: estacionalidad ---
FRACCION_NIVEL2 = 0.35
SEMILLAS_NIVEL2 = list(range(5))

# ==========================================================================
# Utilidades
# ==========================================================================
_cache_ghi: dict[str, pd.Series] = {}


def ghi_del_dia(dia: str) -> pd.Series:
    """GHI de cielo claro a 1 minuto para `dia`, cacheada entre llamadas."""
    if dia not in _cache_ghi:
        base.FREQ = "1min"
        ghi_min = base.cargar_mcclear(freq="1min")
        _cache_ghi[dia] = base.recortar_dia(ghi_min, dia)
    return _cache_ghi[dia]


def estacion_de(dia: str) -> str:
    inv = {v: k for k, v in DIAS_ESTACION.items()}
    return inv.get(dia, "otro")


def diagnostico(df: pd.DataFrame, ghi: pd.Series) -> dict:
    """Estadisticos rapidos para el manifiesto, sin correr el modelo de planta."""
    dia = ghi > 1
    kc = df.div(ghi, axis=0)[dia]
    h0 = ghi[dia].sum() / 60.0  # Wh/m2 -> kWh/m2 (paso de 1 min)
    h = df.loc[dia].mean(axis=1).sum() / 60.0
    return {
        "irrad_cielo_claro_kwh_m2":
        round(h0 / 1000, 3),
        "irrad_escenario_kwh_m2":
        round(h / 1000, 3),
        "perdida_pct":
        round(100 * (1 - h / h0), 2),
        "kc_min":
        round(float(kc.to_numpy().min()), 3),
        "kc_max":
        round(float(kc.to_numpy().max()), 3),
        "dispersion_max_kc":
        round(float((kc.max(axis=1) - kc.min(axis=1)).max()), 3),
    }


def guardar(df: pd.DataFrame, carpeta: str, nombre: str) -> str:
    os.makedirs(carpeta, exist_ok=True)
    destino = os.path.join(carpeta, f"{nombre}.csv")
    df.to_csv(destino, float_format="%.3f")
    return destino


# ==========================================================================
# Corridas
# ==========================================================================
def correr_e3(dia, fraccion, direccion, semilla,
              geo) -> tuple[pd.DataFrame, dict]:
    e3.FREQ = "1min"
    ghi = ghi_del_dia(dia)
    df, campo = e3.escenario_3(ghi,
                               fraccion=fraccion,
                               direccion=direccion,
                               semilla=semilla,
                               geometria=geo)
    diag = diagnostico(df, ghi)
    diag["n_nubes"] = len(campo)
    return df, diag


def correr_e4(dia, fraccion, direccion, semilla,
              geo) -> tuple[pd.DataFrame, dict]:
    e4.FREQ = e3.FREQ = "1min"
    ghi = ghi_del_dia(dia)
    df, campo, realces, info = e4.escenario_4(ghi,
                                              fraccion_nubes=fraccion,
                                              direccion=direccion,
                                              semilla=semilla,
                                              dia=dia,
                                              geometria=geo)
    diag = diagnostico(df, ghi)
    diag["n_nubes"] = len(campo)
    diag["n_bandas_realce"] = len(realces)
    diag["f_oi_obtenida"] = round(info["f_out"], 4)
    return df, diag


def main() -> None:
    geo = base.cargar_geometria()
    filas = []

    def registrar(nivel, carpeta, escenario, dia, direccion, fraccion, semilla,
                  df, diag):
        dir_txt = "na" if pd.isna(direccion) else str(int(direccion))
        sem_txt = "na" if pd.isna(semilla) else str(semilla)
        nombre = (f"e{escenario}_{estacion_de(dia)}_{dia}_dir{dir_txt}_"
                  f"f{int(round(fraccion*100)):03d}_s{sem_txt}")
        archivo = guardar(df, carpeta, nombre)
        fila = {
            "nivel": nivel,
            "escenario": escenario,
            "dia": dia,
            "estacion": estacion_de(dia),
            "direccion": direccion,
            "fraccion_nubes": fraccion,
            "semilla": semilla,
            "archivo": archivo
        }
        fila.update(diag)
        filas.append(fila)

    # ---------------- nivel 1: barrido de fraccion, por estacion ----------------
    print("nivel 1: barrido de fraccion de nubosidad, por estacion")
    for dia in DIAS_ESTACION.values():
        for frac, semilla in itertools.product(FRACCIONES, SEMILLAS_NIVEL1):
            df3, d3 = correr_e3(dia, frac, DIR_NIVEL1, semilla, geo)
            registrar("1", RUTA_NIVEL1, 3, dia, DIR_NIVEL1, frac, semilla, df3,
                      d3)

            df4, d4 = correr_e4(dia, frac, DIR_NIVEL1, semilla, geo)
            registrar("1", RUTA_NIVEL1, 4, dia, DIR_NIVEL1, frac, semilla, df4,
                      d4)
    n1 = len(DIAS_ESTACION) * len(FRACCIONES) * len(SEMILLAS_NIVEL1) * 2
    print(f"  {n1} corridas -> {RUTA_NIVEL1}/")

    # ---------------- nivel 1b: barrido de direccion (escenario 4) ----------
    print("nivel 1b: barrido de direccion del frente (escenario 4)")
    for direccion, semilla in itertools.product(DIRECCIONES, SEMILLAS_NIVEL1B):
        df4, d4 = correr_e4(DIA_NIVEL1B, FRACCION_NIVEL1B, direccion, semilla,
                            geo)
        registrar("1b", RUTA_NIVEL1B, 4, DIA_NIVEL1B, direccion,
                  FRACCION_NIVEL1B, semilla, df4, d4)
    n1b = len(DIRECCIONES) * len(SEMILLAS_NIVEL1B)
    print(f"  {n1b} corridas -> {RUTA_NIVEL1B}/")

    # ---------------- nivel 2: estacionalidad ----------------
    print("nivel 2: estacionalidad")
    for dia, semilla in itertools.product(DIAS_ESTACION.values(),
                                          SEMILLAS_NIVEL2):
        df3, d3 = correr_e3(dia, FRACCION_NIVEL2, 90.0, semilla, geo)
        registrar("2", RUTA_NIVEL2, 3, dia, 90.0, FRACCION_NIVEL2, semilla,
                  df3, d3)

        df4, d4 = correr_e4(dia, FRACCION_NIVEL2, 90.0, semilla, geo)
        registrar("2", RUTA_NIVEL2, 4, dia, 90.0, FRACCION_NIVEL2, semilla,
                  df4, d4)

    print("nivel 2: escenario 0 (linea de base sin nubes) por estacion")
    for dia in DIAS_ESTACION.values():
        base.FREQ = "1min"
        ghi = ghi_del_dia(dia)
        cols = base.columnas_inversores()
        df0 = pd.DataFrame({c: ghi.to_numpy() for c in cols}, index=ghi.index)
        df0.index.name = "fecha"
        diag = diagnostico(df0, ghi)
        registrar("2", RUTA_NIVEL2, 0, dia, np.nan, 0.0, np.nan, df0, diag)

    n2 = len(DIAS_ESTACION) * len(SEMILLAS_NIVEL2) * 2 + len(DIAS_ESTACION)
    print(f"  {n2} corridas -> {RUTA_NIVEL2}/")

    # ---------------- manifiesto ----------------
    manifiesto = pd.DataFrame(filas)
    os.makedirs(RUTA_ANALISIS, exist_ok=True)
    manifiesto.to_csv(RUTA_MANIFIESTO, index=False)

    print()
    print(f"corridas totales : {len(manifiesto)}")
    print(f"manifiesto       : {RUTA_MANIFIESTO}")
    print()
    print("columnas del manifiesto:", ", ".join(manifiesto.columns))


if __name__ == "__main__":
    main()
