"""
Escenario 2 - frente de nube que barre la planta (Planta PV).

Una banda de sombra de ancho `ANCHO_NUBE` cruza el campo fotovoltaico a la
velocidad aparente de borde `VEL_NUBE`, atenuando la irradiancia al factor
`KC_NUBE`. Cada inversor la ve en un instante distinto segun donde estan sus
modulos: ese es el mecanismo que hace que la potencia de planta sea mas suave
que la de cualquier inversor individual.

Salida: csv con indice `fecha` y una columna por inversor (1-01..1-25,
2-01..2-25), en W/m2.

Uso: editar el bloque CONFIGURACION EDITABLE y correr

    python generar_escenario_2.py

Referencias de los valores por defecto:
  - Velocidad aparente del borde de sombra: media 8.7 m/s en las caidas y
    8.4 m/s en las subidas, <20 m/s en ~98% de los eventos.
    Lappalainen y Valkealahti, Solar Energy 138, 47-52 (2016).
  - Diametro tipico de sombra de nube ~800-1000 m.
    Lappalainen y Valkealahti, Solar Energy 135, 188-196 (2016).
  - Ancho del borde de sombra: transiciones de ~150 m (Lappalainen y
    Valkealahti, IET RPG 11(2), 248-254, 2017); distancia de e-folding de
    160-180 m medida con red densa de piranometros (Witthuhn et al.,
    Atmos. Chem. Phys. 26, 5727-5745, 2026).
"""
import sys
from pathlib import Path

sys.path.insert(0,
                str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas

import os
import re

import numpy as np
import pandas as pd

# ==========================================================================
# CONFIGURACION EDITABLE
# ==========================================================================
DIA = "2024-12-21"  # 'YYYY-MM-DD'
RUTA_MCCLEAR = rutas.MCCLEAR
RUTA_GEOMETRIA = rutas.INVERSORES_XY
RUTA_STRINGS = rutas.STRINGS_XY  # None -> usar huellas
RUTA_OUT = str(rutas.ESCENARIOS_SERIES)  # carpeta donde se guardan las series

FREQ = "1min"  # paso de salida. Ojo: ver nota al pie sobre 5 min
DT_FINO = "10s"  # paso interno de calculo, antes de promediar a FREQ

# --- parametros de la nube ---
VEL_NUBE = 8.5  # m/s, velocidad aparente del BORDE de sombra
DIR_NUBE = 90.0  # azimut del avance del BORDE (0=N, 90=E, 180=S, 270=O)
ANCHO_NUBE = 1000.0  # m, extension de la sombra en la direccion de avance
KC_NUBE = 0.30  # indice de cielo claro bajo la nube (0=opaca, 1=sin nube)
PENUMBRA = 150.0  # m, ancho de la transicion en el borde de la sombra
HORA_CENTRO = None  # None = mediodia solar; o '13:20' / timestamp completo

# --- sitio ---
TZ_OFFSET_HORAS = 3  # UTC -> UTC-3 (Uruguay)
LONGITUD = None  # grados, negativo al Oeste. None = leer del McClear

# --- planta ---
N_CT = 2
INV_POR_CT = 25
MIN_POR_PASO_FUENTE = 60  # McClear en Wh/m2 por minuto -> W/m2
N_PUNTOS_X, N_PUNTOS_Y = 6, 14  # solo si no hay strings_xy.csv


# ==========================================================================
# Planta
# ==========================================================================
def columnas_inversores(n_ct: int = N_CT,
                        inv_por_ct: int = INV_POR_CT) -> list[str]:
    """['1-01', ..., '1-25', '2-01', ..., '2-25']"""
    return [
        f"{ct}-{inv:02d}" for ct in range(1, n_ct + 1)
        for inv in range(1, inv_por_ct + 1)
    ]


def cargar_geometria(ruta: str | None = None) -> pd.DataFrame:
    """
    Posicion de cada inversor y huella (rectangulo) de los modulos que
    alimenta, en metros. x crece hacia el Este, y hacia el Norte, con origen
    en la esquina SO del cerco.
    """
    geo = pd.read_csv(ruta or RUTA_GEOMETRIA).set_index("inversor")
    faltan = {"x_m", "y_m", "x0", "x1", "y0", "y1"} - set(geo.columns)
    if faltan:
        raise KeyError(f"Faltan columnas en la geometria: {sorted(faltan)}")
    return geo


def puntos_muestreo(geo: pd.DataFrame,
                    ruta_strings: str | None = RUTA_STRINGS) -> dict:
    """
    Devuelve, para cada inversor, los puntos del terreno sobre los que se
    promedia la nube.

    Si existe `strings_xy.csv` usa la posicion real de cada string, extraida
    del plano de ubicacion de strings. Es la opcion correcta: los strings son
    todos de 36 modulos, asi que pesan igual, y los bloques irregulares o
    recortados (1-07 junto a la zona sin modulos, 2-18 y 2-19) quedan
    representados sin tener que declarar nada a mano.

    Si no esta el archivo, cae a una grilla regular sobre la huella
    rectangular de cada inversor, que es una aproximacion mas gruesa.
    """
    if ruta_strings and os.path.exists(ruta_strings):
        st = pd.read_csv(ruta_strings)
        pts = {
            inv: sub[["x_m", "y_m"]].to_numpy()
            for inv, sub in st.groupby("inversor")
        }
        faltan = set(geo.index) - set(pts)
        if faltan:
            raise KeyError(f"Sin strings para: {sorted(faltan)}")
        return pts

    pts = {}
    for inv, f in geo.iterrows():
        X, Y = np.meshgrid(np.linspace(f.x0, f.x1, N_PUNTOS_X),
                           np.linspace(f.y0, f.y1, N_PUNTOS_Y))
        pts[inv] = np.column_stack([X.ravel(), Y.ravel()])
    return pts


# ==========================================================================
# Modelo de cielo claro
# ==========================================================================
def cargar_mcclear(ruta: str | None = None,
                   skiprows: int = 37,
                   sep: str = ";",
                   columna: str = "Clear sky GHI",
                   freq: str | None = None) -> pd.Series:
    """
    Lee el CSV de McClear (CAMS) y devuelve la irradiancia en W/m2, en hora
    local (UTC-3) y remuestreada a `freq`.

    El archivo viene en Wh/m2 acumulados por periodo de 1 minuto; por eso se
    multiplica por 60 para pasar a potencia. Si se descargo con otra
    resolucion hay que ajustar MIN_POR_PASO_FUENTE.
    """
    df = pd.read_csv(ruta or RUTA_MCCLEAR, skiprows=skiprows, sep=sep)
    df.columns = df.columns.str.strip().str.lstrip("#").str.strip()

    # 'YYYY-MM-DDThh:mm:ss.0/YYYY-MM-DDThh:mm:ss.0' -> se toma el inicio
    df["Observation period"] = pd.to_datetime(
        df["Observation period"].str.split("/").str[0])
    df = df.set_index("Observation period").sort_index()
    df.index = df.index - pd.Timedelta(hours=TZ_OFFSET_HORAS)
    df.index.name = "fecha"

    df = df.apply(pd.to_numeric, errors="coerce") * MIN_POR_PASO_FUENTE

    # label='right': cada marca temporal cierra el intervalo anterior
    df = df.resample(freq or FREQ, label="right").mean()

    if columna not in df.columns:
        raise KeyError(
            f"No se encontro la columna '{columna}'. Disponibles: {list(df.columns)}"
        )
    return df[columna].rename("ghi")


def recortar_dia(serie: pd.Series, dia: str) -> pd.Series:
    """Muestras del dia pedido (00:00 -> 23:55 para FREQ='5min')."""
    dia_ts = pd.Timestamp(dia)
    tramo = serie.loc[dia_ts:dia_ts + pd.Timedelta(days=1) -
                      pd.Timedelta(FREQ)]
    if tramo.empty:
        raise ValueError(
            f"No hay datos de McClear para {dia}. "
            f"Rango disponible: {serie.index.min()} a {serie.index.max()}")
    return tramo


# ==========================================================================
# Mediodia solar
# ==========================================================================
def leer_coordenadas_mcclear(ruta: str | None = None,
                             n_lineas: int = 40) -> dict:
    """
    Extrae latitud y longitud de la cabecera comentada del CSV de CAMS McClear
    (lineas del tipo '# Longitude (positive East, ISO 19115): <lon>').
    """
    patrones = {"latitud": r"latitude", "longitud": r"longitude"}
    meta: dict[str, float] = {}
    with open(ruta or RUTA_MCCLEAR, "r", encoding="utf-8",
              errors="ignore") as f:
        for _, linea in zip(range(n_lineas), f):
            if not linea.lstrip().startswith("#"):
                break
            for clave, patron in patrones.items():
                if clave in meta:
                    continue
                if re.search(patron, linea, flags=re.IGNORECASE):
                    num = re.search(r"[-+]?\d+(?:\.\d+)?",
                                    linea.split(":")[-1])
                    if num:
                        meta[clave] = float(num.group())
    return meta


def longitud_sitio(ruta_mcclear: str | None = None) -> float:
    """Longitud a usar: la constante LONGITUD o, si es None, la del McClear."""
    if LONGITUD is not None:
        return LONGITUD
    lon = leer_coordenadas_mcclear(ruta_mcclear).get("longitud")
    if lon is None:
        raise ValueError(
            "No se pudo leer la longitud de la cabecera del McClear. "
            "Definir LONGITUD en el bloque de configuracion.")
    return lon


def mediodia_solar(fecha, lon_deg, utc_offset=-3):
    """
    Devuelve el instante (hora reloj local) del mediodia solar para una fecha
    dada, usando la ecuacion del tiempo.

    Parameters
    ----------
    fecha : pd.Timestamp
        Dia para el que se calcula el mediodia solar.
    lon_deg : float
        Longitud del sitio, negativa al oeste de Greenwich (Montevideo ~ -56).
    utc_offset : int
        Offset de zona horaria local respecto a UTC (Uruguay: -3).
    """
    n = fecha.dayofyear
    B = np.deg2rad(360 / 365 * (n - 81))
    EoT = 9.87 * np.sin(2 * B) - 7.53 * np.cos(B) - 1.5 * np.sin(B)  # min
    LSTM = 15 * utc_offset  # meridiano horario (UTC-3 -> -45 grados)
    TC = 4 * (lon_deg - LSTM) + EoT  # correccion temporal, en minutos
    minutos_noon = 12 * 60 - TC  # hora reloj local del transito
    return fecha.normalize() + pd.Timedelta(minutes=minutos_noon)


# ==========================================================================
# Escenario 2
# ==========================================================================
def _smoothstep(z: np.ndarray) -> np.ndarray:
    """Transicion suave 0 -> 1 (borde de penumbra de la sombra)."""
    z = np.clip(z, 0.0, 1.0)
    return z * z * (3.0 - 2.0 * z)


def escenario_2(ghi_dia: pd.Series,
                columnas: list[str] | None = None,
                velocidad: float = VEL_NUBE,
                direccion: float = DIR_NUBE,
                ancho: float = ANCHO_NUBE,
                kc_nube: float = KC_NUBE,
                penumbra: float = PENUMBRA,
                hora_centro=HORA_CENTRO,
                dt_fino: str = DT_FINO,
                geometria: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Frente de nube que barre la planta.

    `velocidad` es la velocidad aparente del BORDE de sombra, es decir la
    componente normal al borde, que es la magnitud que gobierna el sombreado
    parcial. No confundir con la velocidad de traslacion de la sombra
    completa, que en promedio es ~1.5 veces mayor.

    El calculo se hace en una grilla temporal fina (`dt_fino`) y recien
    despues se promedia a FREQ, ponderando por la irradiancia de cielo claro.
    La ponderacion garantiza que el caso sin nube (kc_nube=1) reproduzca
    exactamente el cielo claro, sin error propio del remuestreo.
    """
    columnas = columnas or columnas_inversores()
    geo = geometria if geometria is not None else cargar_geometria()
    faltantes = [c for c in columnas if c not in geo.index]
    if faltantes:
        raise KeyError(f"Sin coordenadas para: {faltantes[:5]}")
    geo = geo.loc[columnas]
    pts = puntos_muestreo(geo)

    # Eje de avance del borde
    az = np.deg2rad(direccion)
    u = np.array([np.sin(az), np.cos(az)])  # (Este, Norte)

    # Instante en que el centro de la nube pasa por el centro del campo
    if hora_centro is None:
        t0 = mediodia_solar(ghi_dia.index[0].normalize(),
                            longitud_sitio(),
                            utc_offset=-TZ_OFFSET_HORAS)
    else:
        t0 = pd.Timestamp(hora_centro)
        if isinstance(hora_centro, str) and "-" not in hora_centro:
            t0 = ghi_dia.index[0].normalize() + pd.Timedelta(hours=t0.hour,
                                                             minutes=t0.minute)
    centro = np.array([
        geo[["x0", "x1"]].to_numpy().mean(), geo[["y0",
                                                  "y1"]].to_numpy().mean()
    ])
    s_centro = centro @ u

    # Grilla fina que cubre el intervalo representado por el indice de salida
    paso = pd.Timedelta(dt_fino)
    fino = pd.date_range(ghi_dia.index[0] - pd.Timedelta(FREQ) + paso,
                         ghi_dia.index[-1],
                         freq=paso)
    seg = (fino - t0).total_seconds().to_numpy()

    # kc(t) por inversor, promediando la sombra sobre su huella de modulos
    kc = np.empty((len(fino), len(columnas)))
    for j, inv in enumerate(columnas):
        s_pts = pts[inv] @ u  # (n_puntos,)
        s_c = s_centro + velocidad * seg  # (n_tiempos,)
        d = s_pts[None, :] - s_c[:, None]  # distancia al centro
        if penumbra > 0:
            sombra = (_smoothstep((d + ancho / 2) / penumbra) * _smoothstep(
                (ancho / 2 - d) / penumbra))
        else:
            sombra = (np.abs(d) <= ancho / 2).astype(float)
        kc[:, j] = 1.0 - (1.0 - kc_nube) * sombra.mean(axis=1)

    # Agregacion al paso de salida, ponderada por la GHI de cielo claro
    peso = (ghi_dia.reindex(ghi_dia.index.union(fino)).interpolate(
        "time").reindex(fino).bfill().ffill().clip(lower=0).to_numpy())
    agr = pd.DataFrame(kc * peso[:, None], index=fino, columns=columnas) \
        .resample(FREQ, label="right", closed="right").sum()
    den = pd.Series(peso, index=fino).resample(FREQ,
                                               label="right",
                                               closed="right").sum()
    hay_luz = np.repeat(den.to_numpy()[:, None] > 0, len(columnas), axis=1)
    kc_paso = agr.div(den, axis=0).where(hay_luz, 1.0)

    df = kc_paso.reindex(ghi_dia.index).mul(ghi_dia, axis=0)
    df.index.name = "fecha"
    return df


# ==========================================================================
# Ejecucion
# ==========================================================================
def main() -> None:
    ghi = recortar_dia(cargar_mcclear(), DIA)
    df = escenario_2(ghi)

    os.makedirs(RUTA_OUT, exist_ok=True)
    destino = os.path.join(RUTA_OUT, f"escenario_2_{DIA}.csv")
    df.to_csv(destino, float_format="%.3f")

    # Diagnostico: cuanto tarda el borde en cruzar la planta y cuanta
    # dispersion entre inversores sobrevive al paso de salida
    geo = cargar_geometria()
    largo = geo.x_m.max() - geo.x_m.min()
    kc = df.div(ghi, axis=0).where(ghi > 1)
    afectados = kc.min(axis=1) < 0.999

    print(f"Escenario 2 | {DIA}")
    print(f"  filas x columnas : {df.shape[0]} x {df.shape[1]}")
    print(f"  rango temporal   : {df.index.min()} -> {df.index.max()}")
    print(f"  GHI max          : {df.to_numpy().max():.1f} W/m2")
    print(f"  nube             : {VEL_NUBE} m/s hacia {DIR_NUBE:.0f} deg, "
          f"ancho {ANCHO_NUBE:.0f} m, kc={KC_NUBE}")
    print(f"  cruce de planta  : {largo:.0f} m / {VEL_NUBE} m/s "
          f"= {largo / VEL_NUBE:.0f} s")
    print(
        f"  pasos afectados  : {int(afectados.sum())} de {len(kc)} (FREQ={FREQ})"
    )
    if afectados.any():
        disp = (kc.max(axis=1) - kc.min(axis=1))[afectados].max()
        print(f"  dispersion max de kc entre inversores : {disp:.3f}")
        if disp < 0.02:
            print("  AVISO: a este paso el barrido espacial casi no se ve. "
                  "Para estudiarlo, usar FREQ = '1min' o menor.")
    print(f"  archivo          : {destino}")


if __name__ == "__main__":
    main()
