"""
Animacion del escenario 4: el campo de nubes con realce cruzando la planta.

Mismo formato que animar_escenario_3.py — mapa arriba con cada inversor
coloreado por su kc y las bandas avanzando, serie temporal abajo con cursor —
con dos diferencias:

  - La escala de color se extiende por encima de kc = 1 para que los realces
    se distingan del cielo claro. El blanco marca exactamente kc = 1.
  - Las bandas de realce se dibujan en dorado, las sombras en rojo.

Por defecto anima una ventana de pocas horas en vez del dia completo, elegida
automaticamente donde se concentran los eventos de sobreirradiancia. A paso
fino, un evento de tres minutos ocupa varios segundos de video en lugar de un
parpadeo, que es lo que hace falta para verlo.

Salida en mp4 si hay ffmpeg; si no, gif. Con GUARDAR_GIF se guarda ademas un
gif mas rapido (1 de cada SALTO_GIF cuadros) con el fondo de afuera de los
ejes transparente. El mp4 mantiene fondo blanco porque no admite
transparencia.

Uso:
    python animar_escenario_4.py
"""
import sys
from pathlib import Path

sys.path.insert(0,
                str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle

import generar_escenario_2 as base
import generar_escenario_3 as e3
import generar_escenario_4 as e4

# ==========================================================================
# CONFIGURACION EDITABLE
# ==========================================================================
PASO_ANIM = "5s"  # resolucion de calculo y de cuadros
SALTO = 1  # 1 de cada SALTO pasos se dibuja
FPS = 20  # a 20 fps y paso de 5 s, 1 s de video = 100 s reales.
# Bajar FPS alarga el video y hace los eventos mas
# legibles; subir SALTO lo acorta y los acelera.
FORMATO = "mp4"  # 'mp4' (necesita ffmpeg) o 'gif'
GUARDAR_GIF = True  # ademas del mp4, guarda un gif con fondo transparente
SALTO_GIF = 4  # el gif dibuja 1 de cada SALTO_GIF cuadros del mp4: va
# SALTO_GIF veces mas rapido y pesa mucho menos
FPS_GIF = 20
DPI_GIF = 80
RUTA_SALIDA = str(
    rutas.carpeta(rutas.IMAGENES / "escenarios" / "generacion") /
    "escenario4_animacion")  # sin extension

# Ventana a animar: 'auto' elige el tramo con mas sobreirradiancia,
# None anima el dia solar completo (lento), o una tupla ('11:00', '14:00').
VENTANA = "auto"
HORAS_VENTANA = 3.0

UMBRAL_SOL = 5.0  # W/m2, por debajo no se anima
CAMINO = 203.0  # y del camino central [m], solo dibujo
MARGEN = 2.2  # m, aire alrededor de cada bloque
MAX_BANDAS_VISIBLES = 60
KC_CE_MAX = 1.15

# Color del extremo superior de la escala, para kc = KC_CE_MAX. El blanco es
# la continuacion natural del amarillo palido con que termina inferno. Si el
# contraste resulta escaso, un celeste como '#8fd3ff' separa mucho mas el
# realce del cielo claro.
COLOR_REALCE = "#8fd3ff"


class GifTransparente(PillowWriter):
    """
    PillowWriter que borra cada cuadro antes de dibujar el siguiente
    (disposal=2). Sin esto, donde el fondo es transparente se sigue viendo el
    cuadro anterior y el reloj del titulo se superpone.
    """

    def finish(self):
        self._frames[0].save(self.outfile,
                             save_all=True,
                             append_images=self._frames[1:],
                             duration=int(1000 / self.fps),
                             loop=0,
                             disposal=2)


def escala_color(n: int = 64):
    """
    Inferno tal cual para las sombras, de modo que kc = 1 caiga en el amarillo
    palido con que ese mapa termina, igual que en la animacion del escenario 3.
    Por encima de 1 la rampa sigue del amarillo hacia COLOR_REALCE.
    """
    kc_min = 1.0 - e3.SS_UMBRAL.max() / 100.0  # sombra mas opaca posible
    lo, hi = kc_min - 0.05, KC_CE_MAX
    p = (1.0 - lo) / (hi - lo)  # posicion de kc = 1 en la rampa
    inf = plt.get_cmap("inferno")
    stops = [(p * i / (n - 1), inf(i / (n - 1))) for i in range(n)]
    stops.append((1.0, COLOR_REALCE))
    return LinearSegmentedColormap.from_list("sombra_realce", stops), lo, hi


# ==========================================================================
def calcular():
    """
    Lee del disco lo que dejo generar_escenario_4: la serie por inversor y la
    geometria del campo. Con el campo y los parametros de advección se
    reconstruye kc a paso fino sin recalcular ni recalibrar nada, de modo que
    la animacion corresponde exactamente al escenario guardado.
    """
    base.FREQ = e3.FREQ = e4.FREQ = "1min"
    campo, realces, info = e4.cargar_campo()
    t_ref = info["t_ref"]
    vel, direccion = info["velocidad"], info["direccion"]

    ghi_min = base.cargar_mcclear(freq="1min")
    geo = base.cargar_geometria()

    dia = pd.Timestamp(e4.DIA)
    idx = pd.date_range(dia,
                        dia + pd.Timedelta(days=1),
                        freq=PASO_ANIM,
                        inclusive="left")
    ghi = (ghi_min.reindex(
        ghi_min.index.union(idx)).interpolate("time").reindex(idx).fillna(0.0))

    az = np.deg2rad(direccion)
    u = np.array([np.sin(az), np.cos(az)])
    pts = base.puntos_muestreo(geo)
    s0 = info["s0"]
    seg = (idx - t_ref).total_seconds().to_numpy()  # origen del csv
    s_perfil, kc_perfil = e4.perfil_kc(campo, realces, info["largo"],
                                       info["penumbra"])

    cols = base.columnas_inversores()
    kc = np.empty((len(idx), len(cols)))
    for j, inv in enumerate(cols):
        s_pts = pts[inv] @ u - s0
        kc[:, j] = np.interp(s_pts[None, :] + vel * seg[:, None], s_perfil,
                             kc_perfil).mean(axis=1)
    kc = pd.DataFrame(kc, index=idx, columns=cols)
    df = kc.mul(ghi, axis=0)

    sol = ghi > UMBRAL_SOL
    df, ghi, kc = df[sol], ghi[sol], kc[sol]

    # --- ventana ---
    if VENTANA == "auto":
        oi = (kc > e4.UMBRAL_OI).any(axis=1).astype(float)
        n = int(pd.Timedelta(hours=HORAS_VENTANA) / pd.Timedelta(PASO_ANIM))
        centro = oi.rolling(n, center=True, min_periods=1).sum().idxmax()
        media = pd.Timedelta(hours=HORAS_VENTANA / 2)
        ini_v, fin_v = centro - media, centro + media
    elif VENTANA is None:
        ini_v, fin_v = df.index[0], df.index[-1]
    else:
        ini_v = dia + pd.Timedelta(VENTANA[0] + ":00")
        fin_v = dia + pd.Timedelta(VENTANA[1] + ":00")
    m = (df.index >= ini_v) & (df.index <= fin_v)
    return df[m], kc[m], ghi[m], geo, campo, realces, info, t_ref


def animar(df, kc, ghi, geo, campo, realces, info, t_ref, ruta=RUTA_SALIDA):
    cols = list(df.columns)
    vel, direccion, pen = (info["velocidad"], info["direccion"],
                           info["penumbra"])
    cmap, lo, hi = escala_color()
    norm = plt.Normalize(lo, hi)

    az = np.deg2rad(direccion)
    u = np.array([np.sin(az), np.cos(az)])
    n = np.array([-u[1], u[0]])

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.2, 9), height_ratios=[3, 1])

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
        y = CAMINO + 4 if f.mitad == "N" else CAMINO - 4
        ax.annotate(inv,
                    xy=(f.x_m, y),
                    fontsize=5,
                    rotation=90,
                    ha="center",
                    va="bottom" if f.mitad == "N" else "top",
                    color="0.2",
                    zorder=6)

    def pool(color_borde, n_max):
        out = []
        for _ in range(n_max):
            b = Polygon(np.zeros((4, 2)),
                        closed=True,
                        fc="0.2",
                        alpha=0.10,
                        ec=color_borde,
                        lw=1.0,
                        ls="--",
                        zorder=3,
                        visible=False)
            ax.add_patch(b)
            out.append(b)
        return out

    sombras = pool("tab:red", MAX_BANDAS_VISIBLES)
    lobulos = pool("goldenrod", MAX_BANDAS_VISIBLES)

    largo_dib = max(x1 - x0, y1 - y0)
    esq = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]]) @ u
    s_min, s_max = esq.min(), esq.max()
    s0 = info["s0"]

    cax = fig.add_axes([0.90, 0.42, 0.025, 0.45])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                      cax=cax,
                      label="$k_c$")
    cb.ax.axhline(1.0, color="0.2", lw=1.2)
    cb.ax.axhline(e4.UMBRAL_OI, color="goldenrod", lw=1.0, ls="--")
    cb.set_ticks([0.2, 0.4, 0.6, 0.8, 1.0, e4.UMBRAL_OI, 1.2, 1.4])

    s_inv = pd.Series(geo[["x_m", "y_m"]].to_numpy() @ u, index=geo.index)
    oeste, este = s_inv.idxmin(), s_inv.idxmax()
    t = df.index
    ax2.plot(t, ghi, ":", color="0.55", lw=1, label="cielo claro")
    ax2.plot(t,
             ghi * e4.UMBRAL_OI,
             "--",
             color="goldenrod",
             lw=0.9,
             label=f"umbral OI ({e4.UMBRAL_OI})")
    ax2.plot(t, df[oeste], lw=0.6, color="tab:blue", alpha=0.75, label=oeste)
    ax2.plot(t, df[este], lw=0.6, color="tab:red", alpha=0.75, label=este)
    ax2.plot(t, df.mean(axis=1), "k-", lw=1.1, label="media de los 50")
    cursor = ax2.axvline(t[0], color="tab:green", lw=1.5)
    ax2.set_ylabel("GHI [W/m$^2$]")
    ax2.set_xlabel("hora local")
    ax2.legend(fontsize=6.5, ncol=5, loc="lower center")
    ax2.grid(alpha=0.25)
    ax2.xaxis.set_major_locator(mdates.MinuteLocator(interval=30))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    campos = {
        "sombra":
        (campo.inicio.to_numpy(), campo.fin.to_numpy(), pen, sombras),
        "realce":
        (realces.inicio.to_numpy(), realces.fin.to_numpy(), pen, lobulos)
    }
    cuadros = range(0, len(t), SALTO)

    def cuadro(i):
        ts = t[i]
        for inv in cols:
            bloques[inv].set_facecolor(cmap(norm(kc[inv].iloc[i])))
        corr = s0 - vel * (ts - t_ref).total_seconds()
        for a_arr, b_arr, pen, parches in campos.values():
            a, b = a_arr + corr, b_arr + corr
            vis = np.where((b + pen > s_min) & (a - pen < s_max))[0]
            for k, parche in enumerate(parches):
                if k < len(vis):
                    j = vis[k]
                    e = []
                    for borde in (a[j] - pen, b[j] + pen):
                        p = u * borde
                        e += [p + n * largo_dib, p - n * largo_dib]
                    parche.set_xy(np.array([e[0], e[1], e[3], e[2]]))
                    parche.set_visible(True)
                else:
                    parche.set_visible(False)
        cursor.set_xdata([ts, ts])
        ax.set_title(
            f"{ts:%H:%M:%S}   |   fracción de nubosidad "
            f"{e3.FRACCION_NUBES:.0%}",
            fontsize=11)
        return list(bloques.values()) + sombras + lobulos + [cursor]

    fig.subplots_adjust(left=0.11,
                        right=0.88,
                        top=0.96,
                        bottom=0.07,
                        hspace=0.20)
    fig.canvas.draw()
    cm_, cs_ = ax.get_position(), ax2.get_position()
    ax2.set_position([cm_.x0, cs_.y0, cm_.width, cs_.height])

    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    destinos = []
    if FORMATO == "mp4" and FFMpegWriter.isAvailable():
        anim = FuncAnimation(fig, cuadro, frames=cuadros, blit=False)
        destino = f"{ruta}.mp4"
        anim.save(destino,
                  writer=FFMpegWriter(fps=FPS, bitrate=2600, codec="libx264"))
        destinos.append((destino, len(cuadros)))
    elif FORMATO == "mp4":
        print("  (ffmpeg no disponible: solo se guarda el gif)")

    if GUARDAR_GIF or FORMATO != "mp4" or not destinos:
        # fondo transparente afuera de los ejes; adentro siguen blancos
        fig.patch.set_alpha(0.0)
        cuadros_gif = range(0, len(t), SALTO * SALTO_GIF)
        anim = FuncAnimation(fig, cuadro, frames=cuadros_gif, blit=False)
        destino = f"{ruta}.gif"
        anim.save(destino,
                  writer=GifTransparente(fps=FPS_GIF),
                  dpi=DPI_GIF,
                  savefig_kwargs={"facecolor": "none"})
        destinos.append((destino, len(cuadros_gif)))
    plt.close(fig)
    return destinos


def main() -> None:
    df, kc, ghi, geo, campo, realces, info, t_ref = calcular()
    oi = kc > e4.UMBRAL_OI
    dur = e4.duraciones_eventos(kc.mean(axis=1), PASO_ANIM)

    print(f"Escenario 4 | {e4.DIA}  ({info['estacion']})")
    print(f"  ventana animada  : {df.index[0]:%H:%M} a {df.index[-1]:%H:%M}"
          f"  ({len(df)} pasos de {PASO_ANIM})")
    print(f"  realces en el dia: {len(realces)} bandas "
          f"(fraccion OI calibrada {info['f_out']:.1%})")
    print(f"  en la ventana    : {int(oi.any(axis=1).sum())} pasos con realce"
          f" | {len(dur)} eventos")
    if len(dur):
        print(f"  duracion         : media {dur.mean():.1f} min | "
              f"max {dur.max():.1f} min")
    print(f"  kc               : {kc.to_numpy().min():.2f} a "
          f"{kc.to_numpy().max():.2f}")
    seg_video = len(range(0, len(df), SALTO)) / FPS
    print(f"  video            : {seg_video:.0f} s  "
          f"(1 s = {pd.Timedelta(PASO_ANIM).total_seconds()*SALTO*FPS/60:.1f} "
          f"min reales)")

    for destino, n in animar(df, kc, ghi, geo, campo, realces, info, t_ref):
        fps = FPS_GIF if destino.endswith(".gif") else FPS
        print(f"  cuadros: {n} ({n/fps:.0f} s) -> {destino}")


if __name__ == "__main__":
    main()
