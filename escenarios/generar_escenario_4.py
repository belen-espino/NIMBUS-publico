"""
Escenario 4 - campo de nubes disperso con realce (sobreirradiancia).

Extiende el escenario 3 permitiendo kc > 1. A los bordes de sombra se les
adosan bandas de realce, porque el fenomeno no existe de forma aislada: la
irradiancia adicional proviene de la dispersion en nubes proximas al disco
solar, de modo que solo puede haber realce donde hay nubes.

Respaldo de los parametros
--------------------------
Frecuencia. Russo, Laguarda y Abal (2021) caracterizan la sobreirradiancia en
Salto sobre cinco anos de medidas de GHI a 1 minuto. Definen evento como
G > G_cs (1 + 0.105), es decir kc > 1.105, y encuentran que el 4.2 % de las
muestras validas cumplen esa condicion. Ambos numeros se usan directamente:
el umbral como piso de amplitud y la fraccion como objetivo de calibracion.

Duracion. Del mismo trabajo, el percentil 95 de la duracion de los eventos
varia con la estacion: ~10.4 min en verano, 11.6 en otono, 8.4 en invierno y
9.0 en primavera (promedio de los cinco anos). Se convierte a cuerda mediante
L = v * dt y se usa para fijar el truncamiento superior de la distribucion.

Tamano minimo. La resolucion de 1 minuto de Russo impide observar eventos mas
cortos, lo que trunca la muestra por debajo de v * 60 s = 510 m. El corte es
conveniente: los realces intensos y pequenos que reporta Jarvela (decenas de
metros) no podrian representarse en un campo unidimensional, donde toda banda
cubre por construccion el ancho completo del bloque de un inversor (175 m).

Amplitud. Jarvela, Lappalainen y Valkealahti (Solar Energy 196, 2020) miden la
irradiancia media sobre areas equivalentes a generadores de distinto tamano:
hasta 1.5 veces el cielo claro para 0.1 MW y por encima de 1.4 veces para
escala MW. Como los bloques de esta planta miden 12.5 x 175 m, se adopta 1.40
como techo. Los mismos autores muestran que los realces mas intensos son los
de menor extension, de modo que la amplitud se sortea con correlacion INVERSA
al tamano, al reves que la opacidad de las nubes en el escenario 3.

Lo que no se representa
-----------------------
Jarvela describe que el perfil tipico de un evento tiene forma de copa, con
maximos junto a los bordes de sombra y una depresion en el medio. Aqui las
bandas son planas con bordes suaves. Tampoco se representan los realces de
pocas decenas de metros ni la no uniformidad dentro de un mismo inversor, que
es la condicion que dispara la fusion de fusibles descrita por do Nascimento.

Uso:
    python generar_escenario_4.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas


import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import generar_escenario_2 as base
import generar_escenario_3 as e3

# ==========================================================================
# CONFIGURACION EDITABLE
# ==========================================================================
DIA = base.DIA
RUTA_MCCLEAR = base.RUTA_MCCLEAR
RUTA_OUT = base.RUTA_OUT
RUTA_FIGURA = str(rutas.carpeta(rutas.IMAGENES / "escenarios" / "generacion") / "escenario4_series.png")

FREQ = "1min"
DT_FINO = "10s"

# --- campo de nubes (se hereda del escenario 3) ---
FRACCION_NUBES = e3.FRACCION_NUBES
BETA = e3.BETA
VEL_NUBE = base.VEL_NUBE
DIR_NUBE = base.DIR_NUBE
PENUMBRA = base.PENUMBRA
SEMILLA = 42

# --- realce ---
UMBRAL_OI = 1.105  # kc a partir del cual hay evento (Russo et al., 2021)
FRACCION_OI = 0.042  # fraccion de muestras con kc > UMBRAL_OI (idem)
KC_CE_MAX = 1.40  # techo de amplitud para un bloque de escala MW (Jarvela)
CORR_TAMANO_KC_CE = 0.6  # 0 = amplitud independiente del tamano, 1 = totalmente
# ligada. Los realces chicos son los mas intensos.

# Percentil 95 de la duracion de los eventos [min], por estacion, promedio de
# los cinco anos analizados por Russo et al. (2021).
P95_DURACION = {
    "verano": 10.4,
    "otono": 11.6,
    "invierno": 8.4,
    "primavera": 9.0
}

TOL_CALIBRACION = 0.005  # tolerancia absoluta sobre la fraccion objetivo
MAX_ITER_CALIBRACION = 25


# ==========================================================================
# Estacion y geometria de los realces
# ==========================================================================
def estacion_de(dia) -> str:
    """Estacion del hemisferio sur para la fecha dada."""
    m = pd.Timestamp(dia).month
    return {
        12: "verano",
        1: "verano",
        2: "verano",
        3: "otono",
        4: "otono",
        5: "otono",
        6: "invierno",
        7: "invierno",
        8: "invierno",
        9: "primavera",
        10: "primavera",
        11: "primavera"
    }[m]


def cuerdas_realce(dia=DIA, velocidad: float = VEL_NUBE) -> tuple:
    """
    Convierte la estadistica de duracion de Russo et al. (2021) en limites de
    cuerda para el sorteo de las bandas de realce.

    La conversion es L = v * dt, con v la velocidad de avance del borde de
    sombra. El minimo corresponde a la resolucion de 1 minuto de sus medidas:
    eventos mas cortos no son observables en esa serie. El maximo se despeja de
    la ley de potencias imponiendo que el percentil 95 de las cuerdas SORTEADAS
    coincida con el percentil 95 de duracion medido para la estacion.

    El percentil 95 de las bandas efectivamente colocadas resulta menor que el
    impuesto aca, porque generar_realces descarta las bandas que no entran en
    el hueco disponible entre nubes. Un evento de diez minutos requiere un
    claro de unos cinco kilometros, y un campo con la fraccion de nubosidad
    tipica casi no los tiene. La distribucion de duraciones no es entonces un
    parametro libre: emerge de la interaccion entre este sorteo y la estructura
    de huecos del campo de nubes.

    Se emplea el mismo exponente BETA que para las cuerdas de sombra. Mol et
    al. (2023) caracterizan ambas poblaciones con leyes de potencias, pero el
    exponente de las cuerdas de realce no fue medido de forma independiente
    para este trabajo, de modo que su reutilizacion es una suposicion.

    Parameters
    ----------
    dia : str o pd.Timestamp
        Fecha del escenario. Solo se usa para determinar la estacion, de la
        que depende el percentil 95 de duracion.
    velocidad : float
        Velocidad de avance del borde de sombra [m/s], para convertir
        duraciones en cuerdas.

    Returns
    -------
    est : str
        Estacion del hemisferio sur correspondiente a `dia`.
    l_min : float
        Cuerda minima [m], igual a un minuto de recorrido.
    l_max : float
        Cuerda maxima [m], truncamiento de la ley de potencias.
    l_95 : float
        Cuerda correspondiente al percentil 95 de duracion medido [m]. Se
        devuelve para poder informarla como objetivo en el diagnostico.
    """
    est = estacion_de(dia)
    l_min = velocidad * 60.0
    l_95 = velocidad * P95_DURACION[est] * 60.0

    e = 1.0 - BETA
    lmax_e = l_min**e + (l_95**e - l_min**e) / 0.95
    if lmax_e <= 0:
        raise ValueError("No hay truncamiento compatible con ese P95")
    return est, l_min, lmax_e**(1.0 / e), l_95


def generar_realces(campo: pd.DataFrame,
                    prob: float,
                    rng,
                    l_min: float,
                    l_max: float,
                    corr: float = CORR_TAMANO_KC_CE) -> pd.DataFrame:
    """
    Bandas de realce adosadas a bordes de sombra.

    Para cada hueco entre nubes consecutivas se decide, con probabilidad
    `prob`, colocar una banda anclada a uno de los dos bordes que lo limitan.

    Todos los sorteos se hacen para todos los huecos y recien despues se
    selecciona por probabilidad. Asi el conjunto de bandas para una `prob`
    dada esta contenido en el de cualquier `prob` mayor, lo que hace que la
    fraccion de sobreirradiancia crezca de forma monotona y la calibracion por
    biseccion converja.
    """
    if len(campo) < 2:
        return pd.DataFrame(columns=["inicio", "fin", "kc"])

    fin_prev = campo.fin.to_numpy()[:-1]
    ini_sig = campo.inicio.to_numpy()[1:]
    hueco = ini_sig - fin_prev
    n = len(hueco)

    u_sel = rng.random(n)
    largo = e3.cuerdas_ley_potencias(n,
                                     rng,
                                     beta=BETA,
                                     l_min=l_min,
                                     l_max=l_max)
    lado = rng.random(n) < 0.5
    u_amp = rng.random(n)

    # La banda no se recorta al hueco: si no entra, ese hueco no lleva realce.
    # Recortarla deformaria la distribucion de duraciones, que es justamente lo
    # que se quiere reproducir. El precio es que las duraciones largas quedan
    # limitadas por la estructura de huecos del campo de nubes.
    sel = (u_sel < prob) & (largo <= hueco)
    if not sel.any():
        return pd.DataFrame(columns=["inicio", "fin", "kc"])

    fin_prev, ini_sig = fin_prev[sel], ini_sig[sel]
    largo, lado, u_amp = largo[sel], lado[sel], u_amp[sel]
    a = np.where(lado, fin_prev, ini_sig - largo)
    b = a + largo

    # amplitud: los realces de menor extension son los mas intensos
    rango = np.argsort(np.argsort(largo)) / max(len(largo) - 1, 1)
    mezcla = (1 - corr) * u_amp + corr * (1 - rango)
    kc = UMBRAL_OI + (KC_CE_MAX - UMBRAL_OI) * mezcla

    return pd.DataFrame({"inicio": a, "fin": b, "kc": kc})


def perfil_kc(campo: pd.DataFrame,
              realces: pd.DataFrame,
              largo: float,
              penumbra: float = PENUMBRA,
              paso: float = e3.PASO_PERFIL) -> tuple:
    """
    Perfil kc(s) con sombras y realces. El realce se suma como perturbacion
    positiva sobre el perfil de sombras, lo que resuelve limpiamente la
    superposicion en la penumbra: alli la sombra todavia atenua y el realce ya
    empieza a crecer, que es lo que se observa junto a los bordes de nube.
    """
    s, kc = e3.perfil_kc(campo, largo, penumbra, paso)
    for f in realces.itertuples():
        if penumbra > 0:
            w = (base._smoothstep((s - f.inicio) / penumbra + 1) *
                 base._smoothstep((f.fin - s) / penumbra + 1))
        else:
            w = ((s >= f.inicio) & (s <= f.fin)).astype(float)
        kc = kc + (f.kc - 1.0) * w
    return s, kc


# ==========================================================================
# Escenario
# ==========================================================================
def escenario_4(ghi_dia: pd.Series,
                columnas: list[str] | None = None,
                fraccion_nubes: float = FRACCION_NUBES,
                fraccion_oi: float = FRACCION_OI,
                velocidad: float = VEL_NUBE,
                direccion: float = DIR_NUBE,
                dt_fino: str = DT_FINO,
                semilla: int | None = SEMILLA,
                dia=DIA,
                geometria: pd.DataFrame | None = None) -> tuple:
    """Devuelve (GHI por inversor, campo de nubes, bandas de realce, info)."""
    columnas = columnas or base.columnas_inversores()
    geo = geometria if geometria is not None else base.cargar_geometria()
    geo = geo.loc[columnas]
    pts = base.puntos_muestreo(geo)

    az = np.deg2rad(direccion)
    u = np.array([np.sin(az), np.cos(az)])

    paso = pd.Timedelta(dt_fino)
    fino = pd.date_range(ghi_dia.index[0] - pd.Timedelta(FREQ) + paso,
                         ghi_dia.index[-1],
                         freq=paso)
    seg = (fino - fino[0]).total_seconds().to_numpy()

    s_pts_todos = np.concatenate([p @ u for p in pts.values()])
    largo = (velocidad * seg[-1] + (s_pts_todos.max() - s_pts_todos.min()) +
             e3.L_MAX)

    est, l_min, l_max, l_95 = cuerdas_realce(dia, velocidad)

    rng = np.random.default_rng(semilla)
    campo = e3.generar_campo(largo, rng, fraccion_nubes)

    peso = (ghi_dia.reindex(ghi_dia.index.union(fino)).interpolate(
        "time").reindex(fino).bfill().ffill().clip(lower=0).to_numpy())
    s0 = s_pts_todos.min()

    def salida(realces):
        _, kc_perfil = perfil_kc(campo, realces, largo)
        kc = np.empty((len(fino), len(columnas)))
        for j, inv in enumerate(columnas):
            s_pts = pts[inv] @ u - s0
            s_eval = s_pts[None, :] + velocidad * seg[:, None]
            kc[:, j] = np.interp(
                s_eval,
                np.arange(-largo * 0.02, largo * 1.02,
                          e3.PASO_PERFIL)[:len(kc_perfil)],
                kc_perfil).mean(axis=1)
        agr = pd.DataFrame(kc * peso[:, None], index=fino,
                           columns=columnas).resample(FREQ,
                                                      label="right",
                                                      closed="right").sum()
        den = pd.Series(peso, index=fino).resample(FREQ,
                                                   label="right",
                                                   closed="right").sum()
        hay_luz = np.repeat(den.to_numpy()[:, None] > 0, len(columnas), axis=1)
        kc_paso = agr.div(den, axis=0).where(hay_luz, 1.0)
        return kc_paso.reindex(ghi_dia.index).mul(ghi_dia, axis=0)

    # La calibracion se hace sobre la salida y no sobre el perfil: el promedio
    # sobre los strings y la agregacion al paso de salida recortan los picos,
    # de modo que la fraccion medida a la salida es sensiblemente menor que la
    # del perfil. El numero que se quiere reproducir es el de la salida, que es
    # el comparable con una medida de piranometro a 1 minuto.
    dia_solar = ghi_dia > 1
    lo, hi, prob, f_out, realces = 0.0, 1.0, 0.5, np.nan, None
    for _ in range(MAX_ITER_CALIBRACION):
        prob = 0.5 * (lo + hi)
        realces = generar_realces(campo, prob,
                                  np.random.default_rng(semilla or 0), l_min,
                                  l_max)
        df = salida(realces)
        kc_m = df.div(ghi_dia, axis=0)[dia_solar].mean(axis=1)
        f_out = float((kc_m > UMBRAL_OI).mean())
        if abs(f_out - fraccion_oi) < TOL_CALIBRACION:
            break
        lo, hi = (prob, hi) if f_out < fraccion_oi else (lo, prob)

    df.index.name = "fecha"
    # t_ref y s0 definen el origen del campo: un punto en la posicion s_p ve
    # el perfil en s_p - s0 + v*(t - t_ref). Se exportan para que la animacion
    # pueda reconstruirlo sin recalcular ni desfasarse.
    info = {
        "estacion": est,
        "l_min": l_min,
        "l_max": l_max,
        "l_95": l_95,
        "prob": prob,
        "f_out": f_out,
        "t_ref": fino[0],
        "s0": float(s0),
        "largo": float(largo),
        "velocidad": velocidad,
        "direccion": direccion,
        "penumbra": PENUMBRA,
        "freq": FREQ
    }
    return df, campo, realces, info


# ==========================================================================
# Exportacion del campo
# ==========================================================================
def guardar_campo(campo: pd.DataFrame,
                  realces: pd.DataFrame,
                  info: dict,
                  ruta_out: str = RUTA_OUT,
                  dia=DIA) -> str:
    """
    Guarda las bandas del campo y los parametros de advección.

    El csv del escenario tiene solo la irradiancia por inversor. Para poder
    redibujar el campo, o reconstruirlo a otro paso temporal, hace falta ademas
    la geometria de las bandas y el origen (t_ref, s0) respecto del cual se
    desplazan.
    """
    import json

    bandas = pd.concat(
        [campo.assign(tipo="sombra"),
         realces.assign(tipo="realce")]).sort_values("inicio")
    destino = os.path.join(ruta_out, f"campo_4_{dia}.csv")
    bandas.to_csv(destino, index=False, float_format="%.2f")

    meta = {
        k: (str(v) if isinstance(v, pd.Timestamp) else v)
        for k, v in info.items()
    }
    with open(destino.replace(".csv", ".json"), "w") as f:
        json.dump(meta, f, indent=2)
    return destino


def cargar_campo(ruta_out: str = RUTA_OUT, dia=DIA) -> tuple:
    """Lee lo que dejo guardar_campo: (sombras, realces, parametros)."""
    import json

    destino = os.path.join(ruta_out, f"campo_4_{dia}.csv")
    bandas = pd.read_csv(destino)
    with open(destino.replace(".csv", ".json")) as f:
        info = json.load(f)
    info["t_ref"] = pd.Timestamp(info["t_ref"])
    return (bandas[bandas.tipo == "sombra"].reset_index(drop=True),
            bandas[bandas.tipo == "realce"].reset_index(drop=True), info)


# ==========================================================================
# Diagnostico
# ==========================================================================
def duraciones_eventos(kc_medio: pd.Series, freq: str = FREQ) -> np.ndarray:
    """Duraciones [min] de las rachas consecutivas con kc > UMBRAL_OI."""
    oi = (kc_medio > UMBRAL_OI).to_numpy()
    if not oi.any():
        return np.array([])
    corte = np.diff(np.concatenate([[0], oi.view(np.int8), [0]]))
    ini = np.where(corte == 1)[0]
    fin = np.where(corte == -1)[0]
    return (fin - ini) * pd.Timedelta(freq).total_seconds() / 60.0


def figura(df: pd.DataFrame,
           ghi: pd.Series,
           geo: pd.DataFrame,
           ruta: str = RUTA_FIGURA) -> None:
    az = np.deg2rad(DIR_NUBE)
    u = np.array([np.sin(az), np.cos(az)])
    s = pd.Series(geo[["x_m", "y_m"]].to_numpy() @ u, index=geo.index)
    primero, ultimo = s.idxmin(), s.idxmax()
    dia = ghi > 1

    fig, (ax, ax2) = plt.subplots(2,
                                  1,
                                  figsize=(12, 7.5),
                                  sharex=True,
                                  height_ratios=[2, 1])
    ax.plot(ghi[dia], color="0.6", ls=":", lw=1.2, label="cielo claro")
    ax.plot(df.loc[dia, primero],
            color="tab:blue",
            lw=0.8,
            alpha=0.85,
            label=primero)
    ax.plot(df.loc[dia, ultimo],
            color="tab:red",
            lw=0.8,
            alpha=0.85,
            label=ultimo)
    ax.plot((ghi * UMBRAL_OI)[dia],
            color="tab:orange",
            ls="--",
            lw=1,
            label=f"umbral OI ({UMBRAL_OI})")
    ax.set_ylabel("GHI [W/m$^2$]")
    ax.legend(fontsize=8, ncol=4, loc="upper right")
    ax.grid(alpha=0.25)
    ax.set_title(
        f"Escenario 4 — nubes con realce, {DIA}   |   "
        f"f_nubes={FRACCION_NUBES:.0%}, f_OI={FRACCION_OI:.1%}",
        fontsize=11)

    kc = df.div(ghi, axis=0)[dia]
    ax2.plot(kc.mean(axis=1), color="tab:green", lw=0.7)
    ax2.axhline(1.0, color="0.4", lw=0.8)
    ax2.axhline(UMBRAL_OI, color="tab:orange", ls="--", lw=0.9)
    ax2.set_ylabel("$k_c$ medio\nde planta")
    ax2.set_xlabel("hora local")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    fig.savefig(ruta, dpi=140)
    plt.close(fig)


# ==========================================================================
def main() -> None:
    base.FREQ = FREQ
    e3.FREQ = FREQ
    ghi = base.recortar_dia(base.cargar_mcclear(freq="1min"), DIA)

    geo = base.cargar_geometria()
    df, campo, realces, info = escenario_4(ghi, geometria=geo)

    os.makedirs(RUTA_OUT, exist_ok=True)
    destino = os.path.join(RUTA_OUT, f"escenario_4_{DIA}.csv")
    df.to_csv(destino, float_format="%.3f")
    destino_campo = guardar_campo(campo, realces, info)
    figura(df, ghi, geo)

    dia = ghi > 1
    kc = df.div(ghi, axis=0)[dia]
    kc_medio = kc.mean(axis=1)
    f_out = float((kc_medio > UMBRAL_OI).mean())
    dur = duraciones_eventos(kc_medio)
    largo_ce = realces.fin - realces.inicio
    h0 = ghi[dia].sum() * pd.Timedelta(FREQ).total_seconds() / 3.6e6
    h4 = df.loc[dia].mean(
        axis=1).sum() * pd.Timedelta(FREQ).total_seconds() / 3.6e6

    print(f"Escenario 4 | {DIA}  ({info['estacion']}, semilla {SEMILLA})")
    print(f"  filas x columnas : {df.shape[0]} x {df.shape[1]}  (FREQ={FREQ})")
    print()
    print("  -- campo de nubes --")
    print(f"  nubes            : {len(campo)}")
    print(f"  cuerda de sombra : media {(campo.fin-campo.inicio).mean():.0f} m"
          f" | mediana {(campo.fin-campo.inicio).median():.0f} m")
    print()
    print("  -- realce --")
    print(f"  bandas generadas : {len(realces)}  "
          f"(prob. por hueco {info['prob']:.3f})")
    print(f"  cuerda de realce : {info['l_min']:.0f} a {info['l_max']:.0f} m  "
          f"(P95 objetivo {info['l_95']:.0f} m = "
          f"{P95_DURACION[info['estacion']]:.1f} min)")
    print(f"  cuerda obtenida  : media {largo_ce.mean():.0f} m | "
          f"P95 {np.percentile(largo_ce, 95):.0f} m")
    huecos = campo.inicio.to_numpy()[1:] - campo.fin.to_numpy()[:-1]
    print(f"  huecos disponibles: mediana {np.median(huecos):.0f} m | "
          f"solo {100*(huecos > info['l_95']).mean():.0f} % supera el P95 "
          f"objetivo")
    print(f"  kc de las bandas : {realces.kc.min():.2f} a "
          f"{realces.kc.max():.2f} (media {realces.kc.mean():.2f})")
    print()
    print("  -- validacion contra Russo et al. (2021) --")
    print(f"  fraccion con kc>{UMBRAL_OI}: objetivo {FRACCION_OI:.1%} | "
          f"obtenida {f_out:.1%}")
    if len(dur):
        print(f"  duracion de eventos : media {dur.mean():.1f} min | "
              f"P95 {np.percentile(dur, 95):.1f} min | "
              f"referencia P95 {P95_DURACION[info['estacion']]:.1f} min")
        print(
            f"  eventos en el dia   : {len(dur)}  "
            f"(referencia {info['estacion']}: "
            f"{ {'verano':10.4,'otono':7.1,'invierno':3.8,'primavera':6.9}[info['estacion']]:.1f} por dia)"
        )
    print(f"  kc maximo alcanzado : {kc.to_numpy().max():.3f}")
    print()
    print(f"  irradiacion cielo claro : {h0:.3f} kWh/m2")
    print(f"  irradiacion escenario 4 : {h4:.3f} kWh/m2  "
          f"({(1 - h4/h0)*100:.1f} % menos que cielo claro)")
    print()
    print(f"  archivo : {destino}")
    print(f"  campo   : {destino_campo} (+ .json)")
    print(f"  figura  : {RUTA_FIGURA}")


if __name__ == "__main__":
    main()
