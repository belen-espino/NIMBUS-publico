"""
Figura esquematica del borde de sombra sobre la planta.

La sombra de la nube avanza hacia la derecha (v_sombra). Su borde delantero
esta inclinado, de modo que la normal al borde forma un angulo con la
direccion de traslacion (36 grados en promedio, Lappalainen y Valkealahti
2016a). La velocidad aparente del borde es la proyeccion de v_sombra sobre
esa normal. El borde no es una linea neta sino una franja de transicion.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Arc

# ==========================================================================
# PARAMETROS (editables)
# ==========================================================================
ANGULO = 36.0           # grados, entre v_sombra y la normal al borde
ANCHO_FRANJA = 40.0     # m, ancho de la franja de transicion (solo dibujo)

ANCHO_PLANTA, ALTO_PLANTA = 400.0, 240.0
X0, Y0 = 0.0, 0.0       # esquina inferior izquierda de la planta

# punto del borde donde se dibujan las flechas (dentro de la planta)
P_BORDE = np.array([170.0, 120.0])

XLIM = (-80.0, 520.0)
YLIM = (-70.0, 310.0)

# ==========================================================================
a = np.deg2rad(ANGULO)
n = np.array([np.cos(a), np.sin(a)])      # normal al borde (hacia lo iluminado)
d = np.array([-np.sin(a), np.cos(a)])     # direccion a lo largo del borde
v = np.array([1.0, 0.0])                  # traslacion de la sombra

GRANDE = 2000.0
fig, ax = plt.subplots(figsize=(8, 5.2))

# ---------------- sombra: semiplano detras del borde ----------------
# franja de transicion: tiras finas cuya opacidad decrece hacia lo iluminado
opac_sombra = 0.55
n_tiras = 30
for i in range(n_tiras):
    s0 = -ANCHO_FRANJA / 2 + i * ANCHO_FRANJA / n_tiras
    s1 = s0 + ANCHO_FRANJA / n_tiras * 1.02
    t = (s0 + ANCHO_FRANJA / 2) / ANCHO_FRANJA          # 0 -> 1
    alfa = opac_sombra * (1 - t * t * (3 - 2 * t))     # smoothstep inverso
    pts = [P_BORDE + s0 * n - GRANDE * d, P_BORDE + s0 * n + GRANDE * d,
           P_BORDE + s1 * n + GRANDE * d, P_BORDE + s1 * n - GRANDE * d]
    ax.add_patch(Polygon(pts, closed=True, fc="0.35", alpha=alfa,
                         ec="none", zorder=1))

# zona de sombra plena (detras de la franja)
s_ini = -ANCHO_FRANJA / 2
pts = [P_BORDE + s_ini * n - GRANDE * d, P_BORDE + s_ini * n + GRANDE * d,
       P_BORDE + (s_ini - GRANDE) * n + GRANDE * d,
       P_BORDE + (s_ini - GRANDE) * n - GRANDE * d]
ax.add_patch(Polygon(pts, closed=True, fc="0.35", alpha=opac_sombra,
                     ec="none", zorder=1))

# linea media del borde
ax.plot(*np.array([P_BORDE - GRANDE * d, P_BORDE + GRANDE * d]).T,
        color="0.1", lw=1.2, ls="--", zorder=3)

# ---------------- planta ----------------
ax.add_patch(Rectangle((X0, Y0), ANCHO_PLANTA, ALTO_PLANTA, fill=False,
                       ec="black", lw=1.8, zorder=4))
ax.text(X0 + ANCHO_PLANTA / 2, Y0 - 12, "planta", ha="center", va="top",
        fontsize=11)

# etiquetas de zonas
ax.text(40, 40, "sombreado", fontsize=11, color="white",
        fontweight="bold", zorder=5)
ax.text(ANCHO_PLANTA - 20, ALTO_PLANTA - 30, "iluminado", fontsize=11,
        ha="right", zorder=5)

# etiqueta de la franja
p_lbl = P_BORDE + d * 165
ax.annotate("franja de transición", xy=p_lbl, xytext=(p_lbl[0] + 110, p_lbl[1] + 25),
            fontsize=10, va="center",
            arrowprops=dict(arrowstyle="-", color="0.2", lw=0.8), zorder=6)

# ---------------- flechas desde un punto del borde ----------------
L = 110
ax.annotate("", xy=P_BORDE + v * L, xytext=P_BORDE,
            arrowprops=dict(arrowstyle="-|>", lw=2.4, color="tab:blue"), zorder=7)
ax.text(*(P_BORDE + v * L + np.array([6, -4])), r"$v_\mathrm{sombra}$",
        color="tab:blue", fontsize=13, va="center", zorder=7)

L_n = L * np.cos(a)   # largo de la proyeccion: velocidad aparente
ax.annotate("", xy=P_BORDE + n * L_n, xytext=P_BORDE,
            arrowprops=dict(arrowstyle="-|>", lw=2.4, color="tab:red"), zorder=7)
ax.text(*(P_BORDE + n * L_n + np.array([4, 6])), r"$v_\mathrm{borde}$",
        color="tab:red", fontsize=13, va="bottom", zorder=7)

# proyeccion: linea punteada desde la punta de v_sombra a la punta de v_borde
ax.plot(*np.array([P_BORDE + v * L, P_BORDE + n * L_n]).T,
        color="0.4", lw=0.9, ls=":", zorder=6)

# angulo entre v_sombra y la normal
ax.add_patch(Arc(P_BORDE, 70, 70, theta1=0, theta2=ANGULO,
                 color="0.15", lw=1.2, zorder=7))
am = np.deg2rad(ANGULO / 2)
ax.text(*(P_BORDE + 48 * np.array([np.cos(am), np.sin(am)])),
        f"{ANGULO:.0f}°", fontsize=11, ha="center", va="center", zorder=7)

# marca de angulo recto entre la normal y el borde
s = 12
esq = [P_BORDE + s * n, P_BORDE + s * n + s * d, P_BORDE + s * d]
ax.plot(*np.array(esq).T, color="0.15", lw=1.0, zorder=7)

# ---------------- ajustes ----------------
ax.set_xlim(*XLIM)
ax.set_ylim(*YLIM)
ax.set_aspect("equal")
ax.axis("off")

fig.tight_layout()
fig.savefig(rutas.carpeta(rutas.IMAGENES / "escenarios" / "figuras_tesis") / "figura_borde_sombra3.png",
            dpi=200, bbox_inches="tight")
print("Figura guardada: figura_borde_sombra3.png")
