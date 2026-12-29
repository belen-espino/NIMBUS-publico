"""
script para generar figura simple: p(L) ~ L^-beta (Wood y Field, 2011), en escala log-log. para la tesis.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import numpy as np
import matplotlib.pyplot as plt

BETA = 1.66
L = np.logspace(np.log10(0.1), np.log10(1500), 200)  # km, de 100 m a 1500 km
p = L**(-BETA)

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.loglog(L, p, color="#2E86AB", lw=2)

ax.set_xlabel(r"$L$ (km, escala logarítmica)")
ax.set_ylabel(r"$p(L)$ (km$^{-1}$, escala logarítmica)")
# ax.set_title(r"Distribución de tamaños de nube, $p(L) \propto L^{-\beta}$, $\beta = 1.66$")
ax.grid(True, which="both", alpha=0.25)

fig.tight_layout()
fig.savefig(rutas.carpeta(rutas.IMAGENES / "escenarios" / "figuras_tesis") / "figura_ley_potencias.png", dpi=150)
print("Figura guardada: figura_ley_potencias.png")
