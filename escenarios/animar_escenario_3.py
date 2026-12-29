"""
Animacion del escenario 3: el campo de nubes cruzando la planta a lo largo de
todo el dia solar.

Mismo formato que animar_escenario_2.py — mapa de la planta arriba, con cada
inversor coloreado por su kc y las sombras avanzando, y serie temporal abajo
con un cursor que la recorre — pero la serie es la del dia completo en vez de
la ventana de un unico evento.

Uso:
    python animar_escenario_3.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas


import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon, Rectangle

import generar_escenario_2 as base
import generar_escenario_3 as e3

# ==========================================================================
# CONFIGURACION EDITABLE
# ==========================================================================
PASO_ANIM = "20s"  # resolucion de calculo
SALTO = 12  # 1 de cada SALTO pasos (12 x 20s = 1 cuadro cada 2 min).
# Bajarlo da mas fluidez y un GIF mas pesado.
FPS = 12
UMBRAL_SOL = 5.0  # W/m2, por debajo de esto no se anima (noche)
RUTA_GIF = str(rutas.carpeta(rutas.IMAGENES / "escenarios" / "generacion") / "escenario3_animacion.gif")

CAMINO = 203.0  # y del camino central [m], solo dibujo
MARGEN = 2.2  # m, aire alrededor de cada bloque
CMAP = "inferno"  # oscuro = sombra, claro = sol
MAX_NUBES_VISIBLES = 60


# ==========================================================================
def calcular():
    """Corre el escenario 3 a paso fino sobre el dia solar."""
    e3.FREQ = PASO_ANIM  # escenario_3 lo lee como global
    base.FREQ = PASO_ANIM

    ghi_min = base.cargar_mcclear(freq="1min")
    dia = pd.Timestamp(e3.DIA)
    idx = pd.date_range(dia,
                        dia + pd.Timedelta(days=1),
                        freq=PASO_ANIM,
                        inclusive="left")
    ghi = (ghi_min.reindex(
        ghi_min.index.union(idx)).interpolate("time").reindex(idx).fillna(0.0))

    geo = base.cargar_geometria()
    df, campo = e3.escenario_3(ghi, dt_fino=PASO_ANIM, geometria=geo)
    df = df.dropna()
    ghi = ghi.reindex(df.index)

    # instante en que el campo esta sin desplazar dentro de escenario_3: es el
    # primer paso de su grilla fina, no el primer paso con sol. Si se usa este
    # ultimo, las sombras se dibujan corridas varias horas de advección.
    t_ref = df.index[0]

    sol = ghi > UMBRAL_SOL
    df, ghi = df[sol], ghi[sol]
    kc = df.div(ghi, axis=0).clip(0, 1.2)
    return df, kc, ghi, geo, campo, t_ref


def animar(df, kc, ghi, geo, campo, t_ref, ruta=RUTA_GIF):
    cols = list(df.columns)
    color = plt.get_cmap(CMAP)
    norm = plt.Normalize(e3.KC_MIN - 0.05, 1.0)

    az = np.deg2rad(e3.DIR_NUBE)
    u = np.array([np.sin(az), np.cos(az)])
    n = np.array([-u[1], u[0]])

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
    for inv, f in geo.iterrows():
        p = Rectangle((f.x0 - MARGEN, f.y0 - MARGEN),
                      f.ancho + 2 * MARGEN,
                      f.alto + 2 * MARGEN,
                      ec="0.35",
                      lw=0.5,
                      zorder=2)
        ax.add_patch(p)
        bloques[inv] = p
    for inv, f in geo.iterrows():
        y = CAMINO + 4 if f.mitad == "N" else CAMINO - 4
        ax.annotate(inv,
                    xy=(f.x_m, y),
                    fontsize=5,
                    rotation=90,
                    ha="center",
                    va="bottom" if f.mitad == "N" else "top",
                    color="0.2",
                    zorder=6)

    # Pool de sombras: se reposicionan en cada cuadro las que estan a la vista.
    # Se dibuja el nucleo mas la penumbra de PENUMBRA a cada lado, que es la
    # zona realmente afectada; si se dibujara solo el nucleo, los inversores
    # apareceran oscureciendose sin sombra visible encima.
    bandas = []
    for _ in range(MAX_NUBES_VISIBLES):
        b = Polygon(np.zeros((4, 2)),
                    closed=True,
                    fc="0.2",
                    alpha=0.10,
                    ec="tab:red",
                    lw=1.0,
                    ls="--",
                    zorder=3,
                    visible=False)
        ax.add_patch(b)
        bandas.append(b)

    largo = max(x1 - x0, y1 - y0)
    # rango de s que abarca el area dibujada
    esquinas = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]])
    s_vista = esquinas @ u
    s_min, s_max = s_vista.min(), s_vista.max()

    # origen del campo, igual que en escenario_3
    pts = base.puntos_muestreo(geo)
    s0 = np.concatenate([p @ u for p in pts.values()]).min()
    a_campo = campo.inicio.to_numpy()
    b_campo = campo.fin.to_numpy()

    cax = fig.add_axes([0.90, 0.42, 0.025, 0.45])
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=color),
                 cax=cax,
                 label="$k_c$  (1 = cielo claro)")

    # ---------------- serie temporal del dia ----------------
    s_inv = pd.Series(geo[["x_m", "y_m"]].to_numpy() @ u, index=geo.index)
    oeste, este = s_inv.idxmin(), s_inv.idxmax()
    t = df.index
    ax2.plot(t, ghi, ":", color="0.55", lw=1, label="cielo claro")
    ax2.plot(t, df[oeste], lw=0.5, color="tab:blue", alpha=0.7, label=oeste)
    ax2.plot(t, df[este], lw=0.5, color="tab:red", alpha=0.7, label=este)
    ax2.plot(t, df.mean(axis=1), "k-", lw=1.1, label="media de los 50")
    cursor = ax2.axvline(t[0], color="tab:green", lw=1.5)
    ax2.set_ylabel("GHI [W/m$^2$]")
    ax2.set_xlabel("hora local")
    ax2.legend(fontsize=7, ncol=4, loc="lower center")
    ax2.grid(alpha=0.25)
    ax2.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    cuadros = range(0, len(t), SALTO)

    def cuadro(i):
        ts = t[i]
        for inv in cols:
            bloques[inv].set_facecolor(color(norm(kc[inv].iloc[i])))

        # el campo se desplaza: s_campo -> s_campo - v*dt + s0
        corr = s0 - e3.VEL_NUBE * (ts - t_ref).total_seconds()
        a, b = a_campo + corr, b_campo + corr
        visibles = np.where((b > s_min) & (a < s_max))[0][:MAX_NUBES_VISIBLES]
        for k, banda in enumerate(bandas):
            if k < len(visibles):
                j = visibles[k]
                esq = []
                for borde in (a[j] - e3.PENUMBRA, b[j] + e3.PENUMBRA):
                    p = u * borde
                    esq.append(p + n * largo)
                    esq.append(p - n * largo)
                banda.set_xy(np.array([esq[0], esq[1], esq[3], esq[2]]))
                banda.set_visible(True)
            else:
                banda.set_visible(False)

        cursor.set_xdata([ts, ts])
        ax.set_title(
            f"Escenario 3 — {ts:%H:%M:%S}   |   f={e3.FRACCION_NUBES:.0%}, "
            f"{e3.VEL_NUBE} m/s hacia {e3.DIR_NUBE:.0f}°   "
            f"(sombras: núcleo + penumbra)",
            fontsize=9.5)
        return list(bloques.values()) + bandas + [cursor]

    fig.subplots_adjust(left=0.11,
                        right=0.88,
                        top=0.95,
                        bottom=0.07,
                        hspace=0.18)
    fig.canvas.draw()
    caja_mapa, caja_serie = ax.get_position(), ax2.get_position()
    ax2.set_position(
        [caja_mapa.x0, caja_serie.y0, caja_mapa.width, caja_serie.height])

    anim = FuncAnimation(fig, cuadro, frames=cuadros, blit=False)
    anim.save(ruta, writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"cuadros: {len(cuadros)} (1 cada {SALTO} pasos de {PASO_ANIM}) "
          f"-> {ruta}")


def main() -> None:
    df, kc, ghi, geo, campo, t_ref = calcular()
    print(f"dia solar animado : {df.index[0]:%H:%M} a {df.index[-1]:%H:%M}")
    print(f"pasos de {PASO_ANIM} : {len(df)}")
    print(f"nubes en el campo : {len(campo)}")
    print(f"kc minimo         : {kc.to_numpy().min():.3f}")
    print(f"dispersion maxima entre inversores : "
          f"{(kc.max(axis=1) - kc.min(axis=1)).max():.3f}")
    animar(df, kc, ghi, geo, campo, t_ref)


if __name__ == "__main__":
    main()
