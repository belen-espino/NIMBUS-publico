"""
Generador de escenarios de irradiancia por inversor (Planta PV).

Escenario 0: todos los inversores ven exactamente el modelo de cielo claro
(McClear GHI). Es el caso base contra el que se comparan los demas escenarios.

Uso:
    python generar_escenario.py --dia 2023-08-01 --mcclear Datos/McClear.csv
    python generar_escenario.py --dia 2023-08-01 --escenario 0 --out escenarios/series/

Tambien se puede importar:
    from generar_escenarios import cargar_mcclear, generar_escenario
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas

import os

import pandas as pd
from recurso_solar.utils.utils_solar import mediodia_solar
from config import LONdeg

# ==========================================================================
# CONFIGURACION EDITABLE
# ==========================================================================
DIA = "2024-12-21"  # dia a generar, 'YYYY-MM-DD'
RUTA_MCCLEAR = rutas.MCCLEAR
RUTA_OUT = str(rutas.ESCENARIOS_SERIES)  # carpeta donde se guarda el csv
ESCENARIO = 1  # numero de escenario por defecto

# --------------------------------------------------------------------------
# Configuracion de planta (2 CT x 25 inversores = 50 inversores)
# --------------------------------------------------------------------------
N_CT = 2
INV_POR_CT = 25

FREQ = "5min"  # resolucion temporal de salida
TZ_OFFSET_HORAS = 3  # UTC -> UTC-3 (Uruguay)
MIN_POR_PASO_FUENTE = 60  # McClear en Wh/m2 por minuto -> W/m2


def columnas_inversores(n_ct: int = N_CT,
                        inv_por_ct: int = INV_POR_CT) -> list[str]:
    """['1-01', ..., '1-25', '2-01', ..., '2-25']"""
    return [
        f"{ct}-{inv:02d}" for ct in range(1, n_ct + 1)
        for inv in range(1, inv_por_ct + 1)
    ]


# --------------------------------------------------------------------------
# Lectura del modelo de cielo claro
# --------------------------------------------------------------------------
def cargar_mcclear(
    ruta: str,
    skiprows: int = 37,
    sep: str = ";",
    columna: str = "Clear sky GHI",
    freq: str = FREQ,
) -> pd.Series:
    """
    Lee el CSV de McClear (CAMS) y devuelve la irradiancia en W/m2,
    en hora local (UTC-3) y remuestreada a `freq`.

    El archivo viene en Wh/m2 acumulados por periodo de 1 minuto; por eso se
    multiplica por 60 para pasar a potencia (W/m2). Si el archivo descargado
    tiene otra resolucion hay que ajustar MIN_POR_PASO_FUENTE.
    """
    df = pd.read_csv(ruta, skiprows=skiprows, sep=sep)
    df.columns = df.columns.str.strip()

    # 'YYYY-MM-DDThh:mm:ss.0/YYYY-MM-DDThh:mm:ss.0' -> se toma el inicio
    df["Observation period"] = pd.to_datetime(
        df["Observation period"].str.split("/").str[0])
    df = df.set_index("Observation period").sort_index()

    # UTC -> hora local
    df.index = df.index - pd.Timedelta(hours=TZ_OFFSET_HORAS)
    df.index.name = "fecha"

    df = df.apply(pd.to_numeric, errors="coerce") * MIN_POR_PASO_FUENTE

    # label='right': cada marca temporal cierra el intervalo de 5 min anterior
    df = df.resample(freq, label="right").mean()

    if columna not in df.columns:
        raise KeyError(
            f"No se encontro la columna '{columna}'. Disponibles: {list(df.columns)}"
        )
    return df[columna].rename("ghi")


def recortar_dia(serie: pd.Series, dia: str) -> pd.Series:
    """
    Devuelve las 288 muestras de 5 min del dia pedido (00:00 -> 23:55).

    Nota: con label='right' la marca 00:00 cierra el intervalo 23:55-00:00 del
    dia anterior y el intervalo final del dia queda etiquetado como 00:00 del
    dia siguiente. De noche la GHI es 0, asi que la diferencia es irrelevante,
    pero si se quiere el intervalo estricto usar:
        serie.loc[f"{dia} 00:05":pd.Timestamp(dia) + pd.Timedelta(days=1)]
    """
    dia_ts = pd.Timestamp(dia)
    tramo = serie.loc[dia_ts:dia_ts + pd.Timedelta(days=1) -
                      pd.Timedelta(FREQ)]
    if tramo.empty:
        raise ValueError(
            f"No hay datos de McClear para {dia}. "
            f"Rango disponible: {serie.index.min()} a {serie.index.max()}")
    return tramo


# --------------------------------------------------------------------------
# Escenarios
# --------------------------------------------------------------------------
def escenario_0(ghi_dia: pd.Series, columnas: list[str],
                **kwargs) -> pd.DataFrame:
    """Caso base: cielo claro identico en los 50 inversores."""
    df = pd.DataFrame(
        {col: ghi_dia.to_numpy()
         for col in columnas},
        index=ghi_dia.index,
    )
    df.index.name = "fecha"
    return df


def escenario_1(ghi_dia: pd.Series,
                columnas: list[str],
                prefijo: str = "2-",
                corte: str | pd.Timestamp | None = None,
                v_escalon: int = 0,
                **kwargs) -> pd.DataFrame:
    """
    Igual al escenario 0, pero los inversores cuyo nombre empieza con `prefijo`
    (por defecto todo el CT2) quedan en 0 despues del mediodia solar.
 
    El paso del mediodia solar conserva su valor de cielo claro; el corte
    aplica a partir de la muestra siguiente.
 
    `corte` permite forzar otro instante en lugar del mediodia solar; acepta
    una hora suelta ('13:20') o un timestamp completo.
    """
    df = escenario_0(ghi_dia, columnas)

    if corte is None:
        t_corte = mediodia_solar(ghi_dia.index[0], LONdeg)
    else:
        t_corte = pd.Timestamp(corte)
        if isinstance(corte, str) and "-" not in corte:  # se paso solo la hora
            t_corte = ghi_dia.index[0].normalize() + pd.Timedelta(
                hours=t_corte.hour, minutes=t_corte.minute)

    afectados = [c for c in columnas if c.startswith(prefijo)]
    if not afectados:
        raise ValueError(f"Ningun inversor empieza con '{prefijo}'")

    df.loc[df.index > t_corte, afectados] = v_escalon
    return df


# Registro de escenarios: para agregar uno nuevo basta con definir la funcion
# (misma firma) y sumarla al diccionario.
ESCENARIOS = {
    0: escenario_0,
    1: escenario_1,
}


def generar_escenario(
    dia: str,
    ruta_mcclear: str,
    escenario: int = 0,
    columnas: list[str] | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Devuelve el DataFrame del escenario pedido para el dia indicado."""
    if escenario not in ESCENARIOS:
        raise ValueError(
            f"Escenario {escenario} no definido. Disponibles: {sorted(ESCENARIOS)}"
        )
    ghi = cargar_mcclear(ruta_mcclear)
    ghi_dia = recortar_dia(ghi, dia)
    columnas = columnas or columnas_inversores()
    return ESCENARIOS[escenario](ghi_dia, columnas, **kwargs)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main() -> None:

    df = generar_escenario(DIA, RUTA_MCCLEAR, ESCENARIO)

    os.makedirs(RUTA_OUT, exist_ok=True)
    destino = os.path.join(RUTA_OUT, f"escenario_{ESCENARIO}_{DIA}.csv")
    df.to_csv(destino, float_format="%.3f")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 6))
    for col in df.columns:
        plt.plot(df.index, df[col], label=col)
    plt.legend()
    plt.xlabel("Fecha")
    plt.ylabel("Irradiancia (W/m2)")
    plt.grid()
    plt.show()
    print(f"Escenario {ESCENARIO} | {DIA}")
    print(f"  filas x columnas : {df.shape[0]} x {df.shape[1]}")
    print(f"  rango temporal   : {df.index.min()} -> {df.index.max()}")
    print(f"  GHI max          : {df.to_numpy().max():.1f} W/m2")
    print(f"  archivo          : {destino}")


if __name__ == "__main__":
    main()
