"""
Animacion de la figura de traslacion del escenario 3: la planta queda quieta
y la banda de sombras de nubes la barre de oeste a este a VEL_NUBE.

Usa el mismo campo de nubes que generar_escenario_3.py (misma semilla) y el
mismo estilo que figura_traslacion(). El campo se dibuja con el sentido fisico
de la simulacion: en escenario_3 la planta ve, a medida que pasa el tiempo,
posiciones del campo cada vez mayores, asi que con el avance hacia el este las
posiciones crecientes del campo quedan hacia el oeste (a la izquierda). De
este modo la secuencia de sombras que cruza la planta en la animacion es la
misma que produce la serie temporal del escenario.

Uso:
    python animar_traslacion_escenario_3.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle

import generar_escenario_2 as base
import generar_escenario_3 as e3

# ==========================================================================
# CONFIGURACION EDITABLE
# ==========================================================================
ANCHO_TRAMO = e3.ANCHO_TRAMO_TRASLACION  # m, ventana visible (5000 m)
X_PLANTA = 0.60  # posicion de la planta, como fraccion de la ventana
DT_CUADRO = 5.0  # s de tiempo simulado entre cuadros (5 s x 8.5 m/s = 42 m)
MARGEN_FINAL = 0.20  # fraccion de ventana que sigue avanzando despues de que
# la sombra de referencia termina de pasar la planta
FPS = 20
DPI = 100
# .gif usa Pillow; .mp4 usa ffmpeg (mas liviano, requiere ffmpeg instalado)
RUTA_ANIM = str(e3.DIR_IMG / "escenario3_traslacion.gif")
MAX_NUBES_VISIBLES = 80


# ==========================================================================
def cargar_campo():
    """Mismo campo de nubes que genera main() de generar_escenario_3.py."""
    base.FREQ = e3.FREQ
    ghi = base.recortar_dia(base.cargar_mcclear(freq="1min"), e3.DIA)
    geo = base.cargar_geometria()
    _, campo = e3.escenario_3(ghi, geometria=geo)
    return campo, geo


def sombra_referencia(campo: pd.DataFrame, ancho_tramo: float):
    """Misma eleccion que figura_traslacion: una sombra de tamano intermedio."""
    largo = campo.fin - campo.inicio
    medianas = campo[largo.between(0.2 * ancho_tramo, 0.5 * ancho_tramo)]
    if len(medianas) == 0:
        medianas = campo.loc[[largo.idxmax()]]
    return medianas.iloc[len(medianas) // 2]


def animar(campo: pd.DataFrame,
           geo: pd.DataFrame,
           ancho_tramo: float = ANCHO_TRAMO,
           ruta: str = RUTA_ANIM) -> None:
    az = np.deg2rad(e3.DIR_NUBE)
    u = np.array([np.sin(az), np.cos(az)])
    s_inv = geo[["x_m", "y_m"]].to_numpy() @ u
    ancho = s_inv.max() - s_inv.min()  # extension de la planta en el avance

    v = e3.VEL_NUBE
    ref = sombra_referencia(campo, ancho_tramo)
    L = ref.fin - ref.inicio
    xp = X_PLANTA * ancho_tramo - ancho / 2  # borde oeste de la planta

    # Posicion en pantalla (oeste a la izquierda) de la coordenada c del campo
    # en el instante t:  x = x_ref0 - (c - ref.inicio) + v t.
    # Al inicio la sombra de referencia esta al oeste de la planta, con su
    # borde este a mitad de camino entre el borde de la ventana y la planta.
    x_ref0 = 0.5 * xp
    a_campo = campo.inicio.to_numpy()
    b_campo = campo.fin.to_numpy()
    gris = [str(0.15 + 0.55 * k) for k in campo.kc]

    def pantalla(c, t):
        return x_ref0 - (c - ref.inicio) + v * t

    # dura hasta que la sombra de referencia termina de pasar la planta
    t_fin = (xp + ancho + MARGEN_FINAL * ancho_tramo - (x_ref0 - L)) / v
    tiempos = np.arange(0.0, t_fin + DT_CUADRO, DT_CUADRO)

    # ---------------- figura (estatica) ----------------
    fig, ax = plt.subplots(figsize=(13, 2.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.03)
    ax.axhspan(0, 1, color="#ffe94a", zorder=0)

    sombras = []
    for _ in range(MAX_NUBES_VISIBLES):
        r = Rectangle((0, 0), 0, 1, lw=0, zorder=1, visible=False)
        ax.add_patch(r)
        sombras.append(r)

    ax.add_patch(
        Rectangle((xp, 0.22), ancho, 0.56, fill=False, ec="blue", lw=2.5,
                  zorder=5))
    ax.text(xp + ancho / 2, 0.83, "planta", color="blue", ha="center",
            va="bottom", fontsize=13, zorder=5)

    reloj = ax.text(0.99, 0.04, "", transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=12, family="monospace", zorder=6,
                    bbox=dict(fc="white", ec="0.6", alpha=0.9))

    # la banda ocupa todo el eje, asi que solo queda transparente lo de afuera
    ax.set_xlim(0, ancho_tramo)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.patch.set_alpha(0.0)

    # ---------------- cuadros ----------------
    def cuadro(t):
        izq = pantalla(b_campo, t)  # el fin del campo queda al oeste
        der = pantalla(a_campo, t)
        vis = np.where((der > 0) & (izq < ancho_tramo))[0]
        for k, r in enumerate(sombras):
            if k < len(vis):
                j = vis[k]
                a, b = max(izq[j], 0.0), min(der[j], ancho_tramo)
                r.set_x(a)
                r.set_width(b - a)
                r.set_facecolor(gris[j])
                r.set_visible(True)
            else:
                r.set_visible(False)

        reloj.set_text(f"t = {int(t // 60):02d}:{int(t % 60):02d}")
        return sombras + [reloj]

    anim = FuncAnimation(fig, cuadro, frames=tiempos, blit=False)
    if ruta.endswith(".mp4"):
        # el mp4 no admite transparencia: el fondo queda opaco
        writer = FFMpegWriter(fps=FPS, bitrate=1800)
    else:
        writer = PillowWriter(fps=FPS)
    anim.save(ruta, writer=writer, dpi=DPI,
              savefig_kwargs={"facecolor": "none"})
    plt.close(fig)

    print(f"sombra de referencia : L = {L:.0f} m, kc = {ref.kc:.2f}")
    print(f"planta               : {ancho:.0f} m en el eje de avance")
    print(f"tiempo simulado      : {t_fin/60:.1f} min a {v} m/s")
    print(f"cuadros              : {len(tiempos)} a {FPS} fps "
          f"({len(tiempos)/FPS:.1f} s) -> {ruta}")


def main() -> None:
    campo, geo = cargar_campo()
    animar(campo, geo)


if __name__ == "__main__":
    main()
