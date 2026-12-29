import sys
from pathlib import Path

sys.path.insert(0,
                str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd

cota = 'COTA TOPE DE HINCA'

archivo = rutas.HINCAS
df = pd.read_excel(archivo, sheet_name='Hincas', skiprows=26)
df.drop(columns=['Unnamed: 0', 'Unnamed: 1'], inplace=True)
# --- Datos del dataframe ---
x = df['COORDENADA X'].values
y = df['COORDENADA Y'].values
z = df[cota].values

# --- Grilla de interpolación ---
res = 200
xi = np.linspace(x.min(), x.max(), res)
yi = np.linspace(y.min(), y.max(), res)
Xi, Yi = np.meshgrid(xi, yi)
Zi = griddata((x, y), z, (Xi, Yi), method='cubic')

# --- Coeficientes del plano: z = a*x + b*y + c ---
# Plano general:
a, b, c = 0.0061639485399800345, 0.022859988667242655, -151695.9513817087  # obtenidos de azimuths.py
# Plano local CT1
# a, b, c = -0.0008790591164106702, 0.02266373249312806, -147440.7582269495
# Plano local CT2
# a, b, c = 0.02857012853737519, 0.01571750147035063, -114557.79149898418
graficar_plano = True

# --- Gráfico 3D ---
fig = plt.figure(figsize=(14, 9))
ax = fig.add_subplot(111, projection='3d')

# Superficie del terreno
vmin, vmax = 52, 66
surf = ax.plot_surface(Xi,
                       Yi,
                       Zi,
                       cmap='terrain',
                       vmin=vmin,
                       vmax=vmax,
                       alpha=0.85,
                       edgecolor='none',
                       rstride=2,
                       cstride=2)
fig.colorbar(surf, ax=ax, shrink=0.5, label=f'{cota} (m)')

# Puntos reales
# ax.scatter(x, y, z, c='red', s=10, depthshade=True, label='Puntos medidos')

# Plano
if graficar_plano:
    Zi_plano = a * Xi + b * Yi + c
    ax.plot_surface(Xi,
                    Yi,
                    Zi_plano,
                    color='blue',
                    alpha=0.3,
                    edgecolor='none',
                    label='Plano ajustado')
    # Hack para que aparezca en la leyenda (plot_surface no soporta label directamente)
    from matplotlib.patches import Patch
    proxy = Patch(facecolor='blue',
                  alpha=0.3,
                  label=f'Plano: z={a}x + ({b})y + {c}')
    ax.legend(handles=[proxy], loc='upper left')

ax.set_xlabel('Coordenada X')
ax.set_ylabel('Coordenada Y')
ax.set_zlabel(f'{cota} (m)')
# ax.set_title(f'Superficie 3D — {cota}')

# Fondo transparente (figura, ejes y paneles 3D)
fig.patch.set_alpha(0)
ax.patch.set_alpha(0)
for eje in (ax.xaxis, ax.yaxis, ax.zaxis):
    eje.set_pane_color((1, 1, 1, 0))

# Ángulo de vista (ajustá a gusto)
ax.view_init(elev=30, azim=225)

plt.tight_layout()
from matplotlib.animation import FuncAnimation, FFMpegWriter


def rotate(frame):
    ax.view_init(elev=25, azim=frame)
    return []


#Menos frames (cada 3° en vez de cada 1°)
ani = FuncAnimation(fig,
                    rotate,
                    frames=np.arange(0, 360, 1),
                    interval=40,
                    blit=False)

# GIF (transparencia de 1 bit: los bordes suavizados pueden verse algo dentados)
ani.save(f'{rutas.IMAGENES}/topologia/terreno_3d.gif',
         writer='pillow',
         fps=20,
         dpi=80,
         savefig_kwargs={'transparent': True})
# WebM VP9 con canal alfa (el MP4/H.264 no soporta transparencia)
ani.save(f'{rutas.IMAGENES}/topologia/terreno_3d.webm',
         writer=FFMpegWriter(fps=25,
                             codec='libvpx-vp9',
                             extra_args=['-pix_fmt', 'yuva420p']),
         dpi=150,
         savefig_kwargs={'transparent': True})
print('Saved!')
plt.show()
