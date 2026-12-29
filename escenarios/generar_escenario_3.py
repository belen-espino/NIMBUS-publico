"""
Escenario 3 - campo de nubes disperso que barre la planta durante todo el dia.

Generaliza el escenario 2: en vez de una sola banda de sombra, se genera una
secuencia de nubes con tamanos, huecos y opacidades sorteados, y se la hace
advectar sobre la planta a velocidad y direccion constantes (hipotesis de
turbulencia congelada de Taylor). Cada inversor ve la secuencia desplazada en
el tiempo segun donde estan sus modulos.

Respaldo de los parametros
--------------------------
Tamano de las nubes. La distribucion de cuerdas de nube sigue una ley de
potencias n(L) ~ L^-beta con beta = 1.66 +/- 0.04 entre 0.1 y 1500 km
(Wood y Field, J. Climate 68, 2011). Mol et al. (2023) confirman el mismo
exponente midiendo directamente cuerdas de SOMBRA a partir de series de
irradiancia: alpha = -1.643 +/- 0.039 con truncamiento exponencial.
Con beta = 1.66 y el rango [L_MIN, L_MAX] de abajo, la muestra reproduce las
estadisticas medidas por Lappalainen y Valkealahti (Solar Energy 135, 2016):
diametro medio de sombra ~800 m y mediana ~300 m. El script lo verifica y lo
informa en cada corrida.

Huecos de sol. Tambien siguen una ley de potencias (Mol et al., 2023). Se usa
el mismo exponente y se escala la distribucion para alcanzar la fraccion de
nubosidad pedida.

Opacidad. Se muestrea de la distribucion de intensidad de sombreado medida por
Lappalainen y Valkealahti (Solar Energy 112, 2015) sobre unas 134.000
transiciones de irradiancia, digitalizada de su figura 2. No se adopta una
forma parametrica: el muestreo es por transformada inversa sobre la curva
medida. El script verifica la digitalizacion contra dos estadisticos que el
paper publica en el texto y que no figuran en el grafico.

La distribucion proviene de mediciones en Tampere, Finlandia. Al no disponerse
de una caracterizacion equivalente para la region, se la adopta suponiendo que
la proporcion de nubes opticamente delgadas no difiere sustancialmente. Es el
supuesto mas expuesto del escenario y corresponde incluirlo en el analisis de
sensibilidad.

Borde de sombra. PENUMBRA se hereda del escenario 2 (150 m).

Uso:
    python generar_escenario_3.py
"""
import sys
from pathlib import Path

sys.path.insert(0,
                str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import generar_escenario_2 as base
from matplotlib.patches import Rectangle
# ==========================================================================
# CONFIGURACION EDITABLE
# ==========================================================================
DIA = base.DIA
RUTA_MCCLEAR = base.RUTA_MCCLEAR
RUTA_OUT = base.RUTA_OUT
DIR_IMG = rutas.carpeta(rutas.IMAGENES / "escenarios" / "generacion")
RUTA_FIGURA = str(DIR_IMG / "escenario3_series_v2.png")

FREQ = "1min"  # paso de salida (a 5 min se pierde casi toda la senal)
DT_FINO = "10s"  # paso interno de calculo

# --- campo de nubes ---
FRACCION_NUBES = 0.35  # fraccion del recorrido cubierta por sombra
BETA = 1.66  # exponente de la ley de potencias (Wood y Field, 2011)
L_MIN = 100.0  # m, cuerda de nube minima
L_MAX = 10000.0  # m, cuerda de nube maxima
SEMILLA = 42  # None para que cada corrida sea distinta

# Figura opacidad
RUTA_OPACIDAD = str(DIR_IMG / "escenario3_opacidad.png")
# Figura curva digitalizada (solo el panel izquierdo de la de opacidad)
RUTA_CURVA_DIGITALIZADA = str(DIR_IMG / "escenario3_curva_digitalizada.png")
# Figura explicacion perfil
RUTA_PERFIL = str(DIR_IMG / "escenario3_perfil.png")
RUTA_TRASLACION = str(DIR_IMG / "escenario3_traslacion.png")
LARGO_TRAMO = 20000.0  # m, tramo que se dibuja en la figura de perfil
ANCHO_TRAMO_TRASLACION = 5000.0  # m, tramo de la figura de traslación
# --- opacidad de las nubes ---
# Distribucion de intensidad de sombreado SS = 1 - kc, digitalizada de la
# figura 2 de Lappalainen y Valkealahti (Solar Energy 112, 2015). SS_SUPERV[i]
# es el porcentaje de transiciones de irradiancia con intensidad mayor o igual
# a SS_UMBRAL[i], sobre un total de unas 134.000 transiciones reconocidas.
#
# Se usa la distribucion completa y no solo la subpoblacion por encima del
# umbral de relevancia del 40 %: esas sombras tenues son el 70 % de los eventos
# y, aunque individualmente no produzcan perdidas por disparidad, contribuyen
# al balance energetico diario y a la dispersion entre inversores, que son los
# fenomenos que este trabajo estudia.
#
# Los dos ultimos puntos cierran la cola gruesa, que la lectura del grafico
# recorta: el texto del paper indica que un 3,57 % de las transiciones supera
# el 80 % de intensidad.
SS_UMBRAL = np.array([
    11.44, 12.39, 14.73, 16.98, 19.64, 21.49, 23.69, 26.44, 28.92, 32.16,
    36.04, 39.86, 43.51, 49.37, 54.19, 59.86, 64.82, 69.68, 74.68, 79.73,
    85.00, 90.00
])
SS_SUPERV = np.array([
    93.62, 89.47, 79.89, 72.23, 64.47, 59.89, 55.11, 49.57, 44.89, 39.57,
    34.04, 29.26, 24.89, 19.15, 14.89, 10.64, 7.34, 4.15, 1.60, 0.80, 0.20,
    0.00
])

# --- advección (se heredan del escenario 2) ---
VEL_NUBE = base.VEL_NUBE
DIR_NUBE = base.DIR_NUBE
PENUMBRA = base.PENUMBRA

PASO_PERFIL = 20.0  # m, resolucion del perfil de kc a lo largo del recorrido


# ==========================================================================
# Campo de nubes
# ==========================================================================
def cuerdas_ley_potencias(n: int,
                          rng,
                          beta: float = BETA,
                          l_min: float = L_MIN,
                          l_max: float = L_MAX):
    """
    Muestrea n cuerdas de una ley de potencias truncada  p(L) ~ L^-beta
    en [l_min, l_max], por transformada inversa.
    """
    e = 1.0 - beta
    u = rng.random(n)
    return (l_min**e + u * (l_max**e - l_min**e))**(1.0 / e)


def opacidades(n: int, rng) -> np.ndarray:
    """
    Indice de cielo claro de n sombras, muestreado por transformada inversa
    sobre la distribucion medida de intensidad de sombreado.

    SS_SUPERV es una funcion de supervivencia: da la probabilidad de que una
    sombra supere cada intensidad. Su complemento es la acumulada, de modo que
    basta sortear u uniforme y buscar donde la supervivencia vale 1 - u. Los
    arreglos se recorren invertidos porque np.interp exige abscisas crecientes
    y la supervivencia es decreciente.
    """
    u = rng.random(n)
    ss = np.interp(100.0 * (1.0 - u), SS_SUPERV[::-1], SS_UMBRAL[::-1])
    return 1.0 - ss / 100.0


def generar_campo(largo: float,
                  rng,
                  fraccion: float = FRACCION_NUBES) -> pd.DataFrame:
    """
    Secuencia de nubes a lo largo del eje de avance: para cada una, su
    intervalo [inicio, fin] y su indice de cielo claro.

    Los huecos salen de la misma ley de potencias, escalada para que la
    fraccion de recorrido cubierta por sombra sea la pedida.
    """
    if not 0 < fraccion < 1:
        raise ValueError("FRACCION_NUBES tiene que estar entre 0 y 1")

    # cuantas nubes hacen falta, con un margen de sobra
    l_medio = cuerdas_ley_potencias(20000, rng).mean()
    periodo = l_medio / fraccion
    n = int(largo / periodo * 1.4) + 10

    nubes = cuerdas_ley_potencias(n, rng)
    huecos = cuerdas_ley_potencias(n, rng) * (1 - fraccion) / fraccion
    kc = opacidades(n, rng)

    bordes = np.cumsum(np.column_stack([huecos, nubes]).ravel())
    campo = pd.DataFrame({
        "inicio": bordes[0::2],
        "fin": bordes[1::2],
        "kc": kc
    })
    return campo[campo.inicio < largo].reset_index(drop=True)


def perfil_kc(campo: pd.DataFrame,
              largo: float,
              penumbra: float = PENUMBRA,
              paso: float = PASO_PERFIL) -> tuple:
    """
    Perfil kc(s) a lo largo del eje de avance, con bordes en rampa suave.
    Se devuelve como grilla para interpolar despues, que es mucho mas barato
    que evaluar todas las nubes en todos los puntos y todos los instantes.
    """
    s = np.arange(-largo * 0.02, largo * 1.02, paso)
    kc = np.ones_like(s)
    for f in campo.itertuples():
        if penumbra > 0:
            w = (base._smoothstep((s - f.inicio) / penumbra + 1) *
                 base._smoothstep((f.fin - s) / penumbra + 1))
        else:
            w = ((s >= f.inicio) & (s <= f.fin)).astype(float)
        kc = np.minimum(kc, 1.0 - (1.0 - f.kc) * w)
    return s, kc


# ==========================================================================
# Escenario
# ==========================================================================
def escenario_3(ghi_dia: pd.Series,
                columnas: list[str] | None = None,
                fraccion: float = FRACCION_NUBES,
                velocidad: float = VEL_NUBE,
                direccion: float = DIR_NUBE,
                dt_fino: str = DT_FINO,
                semilla: int | None = SEMILLA,
                geometria: pd.DataFrame | None = None) -> tuple:
    """Devuelve (DataFrame de GHI por inversor, campo de nubes generado)."""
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

    # el campo tiene que cubrir todo lo que la nube recorre en el dia
    s_pts_todos = np.concatenate([p @ u for p in pts.values()])
    largo = velocidad * seg[-1] + (s_pts_todos.max() -
                                   s_pts_todos.min()) + L_MAX

    rng = np.random.default_rng(semilla)
    campo = generar_campo(largo, rng, fraccion)
    s_perfil, kc_perfil = perfil_kc(campo, largo)

    # kc por inversor: se corre el campo y se promedia sobre sus strings
    s0 = s_pts_todos.min()
    kc = np.empty((len(fino), len(columnas)))
    for j, inv in enumerate(columnas):
        s_pts = pts[inv] @ u - s0
        s_eval = s_pts[None, :] + velocidad * seg[:, None]
        kc[:, j] = np.interp(s_eval, s_perfil, kc_perfil).mean(axis=1)

    # agregacion al paso de salida, ponderada por la irradiancia de cielo claro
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
    return df, campo


# ==========================================================================
# Figura
# ==========================================================================
def figura(df: pd.DataFrame,
           ghi: pd.Series,
           geo: pd.DataFrame,
           ruta: str = RUTA_FIGURA) -> tuple:
    """Series superpuestas de los dos inversores en extremos opuestos."""
    az = np.deg2rad(DIR_NUBE)
    u = np.array([np.sin(az), np.cos(az)])
    s = pd.Series(geo[["x_m", "y_m"]].to_numpy() @ u, index=geo.index)
    primero, ultimo = s.idxmin(), s.idxmax()
    dist = s.max() - s.min()

    dia = ghi > 1
    fig, (ax, ax2) = plt.subplots(2,
                                  1,
                                  figsize=(12, 7.5),
                                  sharex=True,
                                  height_ratios=[2, 1])

    ax.plot(ghi[dia], color="0.6", ls=":", lw=1.2, label="cielo claro")
    ax.plot(df.loc[dia, primero],
            color="tab:blue",
            lw=0.9,
            alpha=0.85,
            label=f"{primero} (primero en entrar en sombra)")
    ax.plot(df.loc[dia, ultimo],
            color="tab:red",
            lw=0.9,
            alpha=0.85,
            label=f"{ultimo} (ultimo, a {dist:.0f} m)")
    ax.set_ylabel("GHI [W/m$^2$]")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)
    ax.set_title(
        f"Escenario 3 — campo de nubes disperso, {DIA}   |   "
        f"f={FRACCION_NUBES:.0%}, {VEL_NUBE} m/s hacia {DIR_NUBE:.0f}°",
        fontsize=11)

    dif = (df[ultimo] - df[primero])[dia]
    ax2.plot(dif, color="tab:green", lw=0.8)
    ax2.axhline(0, color="0.4", lw=0.8)
    ax2.set_ylabel(f"{ultimo} − {primero}\n[W/m$^2$]")
    ax2.set_xlabel("hora local")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(ruta, dpi=140)
    plt.close(fig)

    # segunda figura: una hora en detalle, donde se ve el desfase
    t0 = df.loc[dia].index[len(df.loc[dia]) // 2]
    v = slice(t0 - pd.Timedelta("30min"), t0 + pd.Timedelta("30min"))
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.plot(ghi[v], color="0.6", ls=":", lw=1.2, label="cielo claro")
    ax.plot(df.loc[v, primero], color="tab:blue", lw=1.4, label=primero)
    ax.plot(df.loc[v, ultimo], color="tab:red", lw=1.4, label=ultimo)
    ax.plot(df.loc[v].mean(axis=1), color="k", lw=2, label="media de los 50")
    ax.set_ylabel("GHI [W/m$^2$]")
    ax.set_xlabel("hora local")
    ax.legend(fontsize=8, ncol=4)
    ax.grid(alpha=0.25)
    ax.set_title(
        f"Escenario 3 — detalle de una hora  ({dist:.0f} m entre "
        f"{primero} y {ultimo}, desfase {dist/VEL_NUBE:.0f} s)",
        fontsize=11)
    fig.tight_layout()
    fig.savefig(ruta.replace(".png", "_detalle.png"), dpi=140)
    plt.close(fig)
    return primero, ultimo, dist


# ==========================================================================
def figura_perfil(campo: pd.DataFrame,
                  largo_tramo: float = LARGO_TRAMO,
                  ruta: str = RUTA_PERFIL) -> float:
    """
    El campo de nubes como objeto geometrico: una banda con franjas de
    distinto ancho y distinta opacidad, y debajo el perfil de kc que le
    corresponde.
 
    Es la figura que muestra de donde salen la media, la mediana y la fraccion
    de nubosidad: las tres se miden sobre esta banda, en metros, antes de que
    intervenga el tiempo.
    """
    ini = campo.inicio.min() + 0.8 * largo_tramo
    fin = ini + largo_tramo
    vis = campo[(campo.fin > ini) & (campo.inicio < fin)]

    s, kc = perfil_kc(campo, fin + L_MAX)
    m = (s >= ini) & (s <= fin)
    s, kc = s[m] - ini, kc[m]

    cubierto = float(
        sum(min(f.fin, fin) - max(f.inicio, ini) for f in vis.itertuples()))
    frac = cubierto / largo_tramo

    fig, (axb, ax) = plt.subplots(2,
                                  1,
                                  figsize=(13, 5.4),
                                  sharex=True,
                                  height_ratios=[1, 3],
                                  gridspec_kw={"hspace": 0.10})

    axb.axhspan(0, 1, color="#ffe94a")
    for f in vis.itertuples():
        a = max(f.inicio, ini) - ini
        b = min(f.fin, fin) - ini
        axb.add_patch(
            Rectangle((a, 0), b - a, 1, color=str(0.15 + 0.55 * f.kc)))
    axb.set_xlim(0, largo_tramo)
    axb.set_ylim(0, 1)
    axb.set_yticks([])
    axb.set_ylabel("campo", fontsize=11)
    # axb.set_title(
    #     f"tramo de {largo_tramo/1000:.0f} km   |   {len(vis)} "
    #     f"sombras   |   fracción = {cubierto:.0f} m / "
    #     f"{largo_tramo:.0f} m = {frac:.0%}",
    #     fontsize=12)

    ax.plot(s, kc, "k-", lw=1.1)
    for f in vis.itertuples():
        a = max(f.inicio, ini) - ini
        b = min(f.fin, fin) - ini
        ax.axvspan(a, b, color="0.5", alpha=0.28, lw=0)
        ax.axvspan(max(a - PENUMBRA, 0), a, color="tab:red", alpha=0.10, lw=0)
        ax.axvspan(b,
                   min(b + PENUMBRA, largo_tramo),
                   color="tab:red",
                   alpha=0.10,
                   lw=0)
    ax.axhline(1, color="0.6", lw=0.8)
    ax.set_ylim(0, 1.08)
    ax.set_xlim(0, largo_tramo)
    ax.set_ylabel("$k_c$", fontsize=13)
    ax.set_xlabel("posición sobre el eje de avance [m]", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.grid(alpha=0.25)
    ax.plot([], [], color="0.5", lw=8, alpha=0.4, label="núcleo de sombra")
    ax.plot([], [],
            color="tab:red",
            lw=8,
            alpha=0.2,
            label=f"penumbra de {PENUMBRA:.0f} m (no entra en la fracción)")
    ax.legend(fontsize=10, loc="lower right", ncol=2, framealpha=0.95)

    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return frac


def figura_traslacion(campo: pd.DataFrame,
                      geo: pd.DataFrame,
                      ancho_tramo: float = ANCHO_TRAMO_TRASLACION,
                      ruta: str = RUTA_TRASLACION) -> None:
    """
    El campo con la planta dibujada a escala y la cuerda L acotada sobre una
    sombra. Muestra que la planta es pequena frente a las sombras y que su
    serie temporal resulta de recorrer este perfil.
    """
    az = np.deg2rad(DIR_NUBE)
    u = np.array([np.sin(az), np.cos(az)])
    s_inv = geo[["x_m", "y_m"]].to_numpy() @ u
    ancho = s_inv.max() - s_inv.min()

    # tramo centrado en una sombra de tamano intermedio, para que entren
    # tambien sombras chicas y claros a los costados
    largo_nubes = campo.fin - campo.inicio
    medianas = campo[largo_nubes.between(0.2 * ancho_tramo, 0.5 * ancho_tramo)]
    if len(medianas) == 0:
        medianas = campo.loc[[largo_nubes.idxmax()]]
    ref = medianas.iloc[len(medianas) // 2]
    ini = ref.inicio - 0.38 * ancho_tramo
    fin = ini + ancho_tramo
    vis = campo[(campo.fin > ini) & (campo.inicio < fin)]

    fig, ax = plt.subplots(figsize=(13, 3.8))
    ax.axhspan(0, 1, color="#ffe94a")
    for f in vis.itertuples():
        a = max(f.inicio, ini) - ini
        b = min(f.fin, fin) - ini
        ax.add_patch(Rectangle((a, 0), b - a, 1,
                               color=str(0.15 + 0.55 * f.kc)))

    # planta a escala, en el claro previo a la sombra de referencia
    xp = (ref.inicio - ini) - ancho - 0.11 * ancho_tramo
    ax.add_patch(
        Rectangle((xp, 0.22), ancho, 0.56, fill=False, ec="blue", lw=2.5))
    ax.text(xp + ancho / 2,
            0.83,
            "planta",
            color="blue",
            ha="center",
            va="bottom",
            fontsize=13)
    ax.annotate("",
                xy=(0.5 * ancho_tramo + 0.12 * ancho_tramo, 0.50),
                xytext=(0.5 * ancho_tramo, 0.50),
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color="black"))
    ax.text(0.56 * ancho_tramo,
            0.56,
            r"$v_{\mathrm{sombra\ nubes}}$",
            color="black",
            ha="center",
            va="bottom",
            fontsize=14)

    # cuerda L acotada sobre la sombra de referencia
    a, b = ref.inicio - ini, ref.fin - ini
    ax.annotate("",
                xy=(a, 1.10),
                xytext=(b, 1.10),
                annotation_clip=False,
                arrowprops=dict(arrowstyle="<|-|>", lw=1.8, color="k"))
    ax.text((a + b) / 2, 1.15, "$L$", ha="center", va="bottom", fontsize=16)
    for xv in (a, b):
        ax.plot([xv, xv], [1.0, 1.13], color="k", lw=1, clip_on=False)

    ax.set_xlim(0, ancho_tramo)
    ax.set_ylim(0, 1.10)
    ax.set_yticks([])
    ax.set_xlabel("posición sobre el eje de avance [m]", fontsize=13)
    ax.tick_params(labelsize=12)
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ==========================================================================
def figura_opacidad(campo: pd.DataFrame, ruta: str = RUTA_OPACIDAD) -> None:
    """
    La distribucion de intensidad de sombreado: a la izquierda la curva
    digitalizada de la fuente, a la derecha la muestra que efectivamente
    genera el escenario.
 
    La comparacion muestra que el sorteo reproduce la forma de la curva: las
    intensidades bajas son mucho mas frecuentes que las altas, en la misma
    proporcion en que fueron observadas.
    """
    intensidad = (1.0 - campo.kc) * 100.0

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax.plot(SS_UMBRAL, SS_SUPERV, "o-", color="tab:blue", ms=4, lw=1.4)
    ax.set_xlabel("intensidad de sombreado [%]", fontsize=11)
    ax.set_ylabel("sombras que la superan [%]", fontsize=11)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.3)
    # ax.set_title("Curva digitalizada de la fuente", fontsize=11)

    ax2.hist(intensidad,
             bins=25,
             density=True,
             color="tab:orange",
             alpha=0.8,
             edgecolor="white",
             lw=0.5)
    ax2.set_xlabel("intensidad de sombreado [%]", fontsize=11)
    ax2.set_ylabel("densidad", fontsize=11)
    ax2.set_xlim(0, 100)
    ax2.tick_params(labelsize=10)
    ax2.grid(alpha=0.3)
    # ax2.set_title(f"Muestra generada ({len(campo)} sombras)", fontsize=11)

    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    fig.show()
    plt.close(fig)


# ==========================================================================
def figura_curva_digitalizada(ruta: str = RUTA_CURVA_DIGITALIZADA) -> None:
    """
    Solo la curva digitalizada de la fuente (panel izquierdo de
    figura_opacidad): porcentaje de sombras cuya intensidad de sombreado
    supera cada valor.
    """
    fig, ax = plt.subplots(figsize=(5.5, 4))

    ax.plot(SS_UMBRAL, SS_SUPERV, "o-", color="tab:blue", ms=4, lw=1.4)
    ax.set_xlabel("Intensidad de sombreado [%]", fontsize=11)
    ax.set_ylabel("Sombras que la superan [%]", fontsize=11)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    fig.show()
    plt.close(fig)


# ==========================================================================


def main() -> None:
    base.FREQ = FREQ  # las funciones de base lo leen global
    ghi = base.recortar_dia(base.cargar_mcclear(freq="1min"), DIA)
    if FREQ != "1min":
        idx = pd.date_range(pd.Timestamp(DIA),
                            periods=int(
                                pd.Timedelta(days=1) / pd.Timedelta(FREQ)),
                            freq=FREQ)
        ghi = (ghi.reindex(
            ghi.index.union(idx)).interpolate("time").reindex(idx))

    geo = base.cargar_geometria()
    df, campo = escenario_3(ghi, geometria=geo)

    os.makedirs(RUTA_OUT, exist_ok=True)
    destino = os.path.join(RUTA_OUT, f"escenario_3_{DIA}.csv")
    # df.to_csv(destino, float_format="%.3f")
    primero, ultimo, dist = figura(df, ghi, geo)
    figura_perfil(campo)
    figura_traslacion(campo, geo)
    figura_opacidad(campo)
    figura_curva_digitalizada()
    print(f"  perfil  : {RUTA_PERFIL} y {RUTA_TRASLACION}")

    dia = ghi > 1
    largo_nubes = (campo.fin - campo.inicio)
    h0 = ghi[dia].sum() * pd.Timedelta(FREQ).total_seconds() / 3.6e6
    h3 = df.loc[dia].mean(
        axis=1).sum() * pd.Timedelta(FREQ).total_seconds() / 3.6e6
    kc = df.div(ghi, axis=0)[dia]

    print(f"Escenario 3 | {DIA}   (semilla {SEMILLA})")
    print(
        f"  filas x columnas   : {df.shape[0]} x {df.shape[1]}  (FREQ={FREQ})")
    print()
    print(f"  nubes generadas    : {len(campo)}")
    print(
        f"  cuerda de nube     : media {largo_nubes.mean():.0f} m | "
        f"mediana {largo_nubes.median():.0f} m | max {largo_nubes.max():.0f} m"
    )
    print(f"     referencia Lappalainen y Valkealahti (2016): media ~800 m, "
          f"mediana ~300 m")
    ss_gen = (1 - campo.kc) * 100
    print(
        f"  kc de las nubes    : {campo.kc.min():.2f} a {campo.kc.max():.2f} "
        f"(media {campo.kc.mean():.2f} | mediana {campo.kc.median():.2f})")
    print(f"  intensidad de sombreado : media {ss_gen.mean():.1f} % | "
          f"mediana {np.median(ss_gen):.1f} %")
    print(f"     verificacion de la digitalizacion:")
    print(f"       sombras con SS>=40% : {100*(ss_gen>=40).mean():.1f} %  "
          f"(medido 29.8 %)")
    if (ss_gen >= 40).any():
        print(
            f"       SS media entre esas : {ss_gen[ss_gen>=40].mean():.1f} %  "
            f"(medido 57.2 %)")
    f_geom = largo_nubes.sum() / (campo.fin.max() - campo.inicio.min())
    print(f"  fraccion nublada   : pedida {FRACCION_NUBES:.0%} | "
          f"geometrica {f_geom:.0%} | "
          f"del dia con kc<0.9 {(kc.mean(axis=1) < 0.9).mean():.0%}")
    print(f"     (la del dia es mayor que la geometrica porque incluye las "
          f"penumbras de {PENUMBRA:.0f} m)")
    print()
    print(f"  irradiacion cielo claro : {h0:.3f} kWh/m2")
    print(f"  irradiacion escenario 3 : {h3:.3f} kWh/m2  "
          f"({(1 - h3/h0)*100:.1f} % menos)")
    print(f"  dispersion max entre inversores : "
          f"{(kc.max(axis=1) - kc.min(axis=1)).max():.3f} de kc")
    print(
        f"  extremos comparados : {primero} y {ultimo}, separados {dist:.0f} m"
    )
    print()
    print(f"  archivo : {destino}")
    print(f"  figuras : {RUTA_FIGURA} y "
          f"{RUTA_FIGURA.replace('.png', '_detalle.png')}")


if __name__ == "__main__":
    main()
