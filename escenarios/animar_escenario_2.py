"""
Animacion del escenario 2: se ve la nube cruzando la planta y cada inversor
oscureciendose a medida que la sombra le tapa los strings.

Sirve para verificar de un vistazo que el escenario hace lo que se espera:
que la sombra entre por donde corresponde, que los inversores se apaguen en
el orden correcto y que la media de planta sea mas suave que los individuales.

Usa las mismas funciones que generar_escenario_2.py, pero calcula a paso fino
(PASO_ANIM) en vez del FREQ de salida: a 5 minutos el evento entero cae en un
solo cuadro y no se ve nada.

Uso:
    python animar_escenario_2.py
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
import matplotlib.dates as mdates
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon, Rectangle

import generar_escenario_2 as G

# ==========================================================================
# CONFIGURACION EDITABLE
# ==========================================================================
PASO_ANIM = "5s"  # resolucion de calculo y de cuadros
MARGEN_MIN = 1.5  # min antes y despues del paso de la nube
FPS = 12
RUTA_GIF = str(rutas.carpeta(rutas.IMAGENES / "escenarios" / "generacion") / "escenario2_animacion.gif")

CAMINO = 203.0  # y del camino central [m], solo dibujo
MARGEN = 2.2  # m, aire alrededor de cada bloque
CMAP = "inferno"  # oscuro = sombra, claro = sol


# ==========================================================================
def calcular():
    """Corre el escenario 2 a paso fino en la ventana del evento."""
    ghi_min = G.cargar_mcclear(freq="1min")
    dia = pd.Timestamp(G.DIA)

    if G.HORA_CENTRO is None:
        t0 = G.mediodia_solar(dia,
                              G.longitud_sitio(),
                              utc_offset=-G.TZ_OFFSET_HORAS)
    else:
        t0 = pd.Timestamp(G.HORA_CENTRO)
        if isinstance(G.HORA_CENTRO, str) and "-" not in G.HORA_CENTRO:
            t0 = dia + pd.Timedelta(hours=t0.hour, minutes=t0.minute)

    # cuanto dura el paso completo: ancho de nube + extension de la planta
    geo = G.cargar_geometria().reset_index()
    u = np.array(
        [np.sin(np.deg2rad(G.DIR_NUBE)),
         np.cos(np.deg2rad(G.DIR_NUBE))])
    s_inv = geo[["x_m", "y_m"]].to_numpy() @ u
    dur = (G.ANCHO_NUBE + 2 * G.PENUMBRA +
           (s_inv.max() - s_inv.min())) / G.VEL_NUBE
    media = pd.Timedelta(seconds=dur / 2) + pd.Timedelta(minutes=MARGEN_MIN)

    # el indice tiene que caer en multiplos exactos de PASO_ANIM: el mediodia
    # solar trae fracciones de segundo y el resample interno no las respeta
    idx = pd.date_range((t0 - media).ceil(PASO_ANIM),
                        (t0 + media).floor(PASO_ANIM),
                        freq=PASO_ANIM)
    ghi = (ghi_min.reindex(
        ghi_min.index.union(idx)).interpolate("time").reindex(idx))

    # FREQ se lee como global dentro de escenario_2, pero dt_fino es un
    # argumento con default fijado al importar: hay que pasarlo explicito.
    G.FREQ = PASO_ANIM
    df = G.escenario_2(ghi, hora_centro=t0, dt_fino=PASO_ANIM)
    # el primer paso queda incompleto porque su intervalo empieza antes de la
    # ventana: se descarta para no arrastrar un NaN a la animacion
    df = df.dropna()
    ghi = ghi.reindex(df.index)
    kc = df.div(ghi, axis=0).clip(0, 1.2)
    return df, kc, ghi, geo, t0, u


def animar(df, kc, ghi, geo, t0, u, ruta=RUTA_GIF):
    cols = list(df.columns)
    color = plt.get_cmap(CMAP)
    norm = plt.Normalize(G.KC_NUBE - 0.05, 1.0)

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.2, 9), height_ratios=[3, 1])

    # ---------------- mapa ----------------
    x0, x1 = geo.x0.min() - 25, geo.x1.max() + 25
    y0, y1 = geo.y0.min() - 25, geo.y1.max() + 25
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]  (Este +)")
    ax.set_ylabel("y [m]  (Norte +)")
    ax.axhline(CAMINO, color="0.5", lw=0.8, zorder=1)

    bloques = {}
    for _, f in geo.iterrows():
        p = Rectangle((f.x0 - MARGEN, f.y0 - MARGEN),
                      f.ancho + 2 * MARGEN,
                      f.alto + 2 * MARGEN,
                      ec="0.35",
                      lw=0.5,
                      zorder=2)
        ax.add_patch(p)
        bloques[f.inversor] = p
    for _, f in geo.iterrows():
        y = CAMINO + 4 if f.mitad == "N" else CAMINO - 4
        ax.annotate(f.inversor,
                    xy=(f.x_m, y),
                    fontsize=5,
                    rotation=90,
                    ha="center",
                    va="bottom" if f.mitad == "N" else "top",
                    color="0.2",
                    zorder=6)

    # banda de sombra, se reposiciona en cada cuadro
    n = np.array([-u[1], u[0]])
    banda = Polygon(np.zeros((4, 2)),
                    closed=True,
                    fc="0.2",
                    alpha=0.10,
                    ec="tab:red",
                    lw=1.6,
                    ls="--",
                    zorder=3)
    ax.add_patch(banda)

    centro = np.array([
        geo[["x0", "x1"]].to_numpy().mean(), geo[["y0",
                                                  "y1"]].to_numpy().mean()
    ])
    s_centro = centro @ u
    largo = max(x1 - x0, y1 - y0)

    cax = fig.add_axes([0.90, 0.42, 0.025, 0.45])
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=color),
                 cax=cax,
                 label="$k_c$  (1 = cielo claro)")

    # ---------------- serie temporal ----------------
    t = df.index
    ax2.plot(t, df.mean(axis=1), "k-", lw=2, label="media de los 50", zorder=3)
    gi = geo.set_index("inversor")
    oeste, este = gi.x_m.idxmin(), gi.x_m.idxmax()
    ax2.plot(t,
             df[oeste],
             lw=1,
             color="tab:blue",
             alpha=0.8,
             label=f"{oeste} (O)")
    ax2.plot(t,
             df[este],
             lw=1,
             color="tab:red",
             alpha=0.8,
             label=f"{este} (E)")
    ax2.plot(t, ghi, ":", color="0.5", lw=1, label="cielo claro")
    cursor = ax2.axvline(t[0], color="tab:green", lw=1.5)
    ax2.set_ylabel("GHI [W/m$^2$]")
    ax2.set_xlabel("hora local")
    ax2.legend(fontsize=7, ncol=4, loc="lower left")
    ax2.grid(alpha=0.25)
    ax2.xaxis.set_major_locator(mdates.MinuteLocator(interval=1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    def cuadro(i):
        ts = t[i]
        for inv in cols:
            bloques[inv].set_facecolor(color(norm(kc[inv].iloc[i])))
        s_c = s_centro + G.VEL_NUBE * (ts - t0).total_seconds()
        esq = []
        for borde in (-G.ANCHO_NUBE / 2, G.ANCHO_NUBE / 2):
            p = u * (s_c + borde)
            esq.append(p + n * largo)
            esq.append(p - n * largo)
        banda.set_xy(np.array([esq[0], esq[1], esq[3], esq[2]]))
        cursor.set_xdata([ts, ts])
        ax.set_title(
            f"Escenario 2 — {ts:%H:%M:%S}   |   nube {G.VEL_NUBE} m/s "
            f"hacia {G.DIR_NUBE:.0f}°, ancho {G.ANCHO_NUBE:.0f} m, "
            f"$k_c$={G.KC_NUBE}",
            fontsize=10)
        return list(bloques.values()) + [banda, cursor]

    # el mapa tiene aspecto igual, asi que su caja es mas angosta que la celda:
    # se dibuja una vez y se copia su extension horizontal a la serie temporal
    fig.subplots_adjust(left=0.11,
                        right=0.88,
                        top=0.95,
                        bottom=0.07,
                        hspace=0.18)
    fig.canvas.draw()
    caja_mapa, caja_serie = ax.get_position(), ax2.get_position()
    ax2.set_position(
        [caja_mapa.x0, caja_serie.y0, caja_mapa.width, caja_serie.height])
    anim = FuncAnimation(fig, cuadro, frames=len(t), blit=False)
    anim.save(ruta, writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"cuadros: {len(t)} ({PASO_ANIM} cada uno) -> {ruta}")


def main() -> None:
    df, kc, ghi, geo, t0, u = calcular()
    print(f"mediodia solar / centro del evento: {t0:%H:%M:%S}")
    print(f"kc minimo alcanzado: {kc.to_numpy().min():.3f}")
    print(f"dispersion maxima entre inversores: "
          f"{(kc.max(axis=1) - kc.min(axis=1)).max():.3f}")
    animar(df, kc, ghi, geo, t0, u)


if __name__ == "__main__":
    main()
