import sys
from pathlib import Path

sys.path.insert(0,
                str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import numpy as np
from matplotlib.patches import Polygon, FancyBboxPatch


def agregar_norte(ax, esquina='superior-izquierda', frac=0.09, rotacion=0):
    """
    Indicador de orientación: dos flechas perpendiculares (N y E) estilo
    aguja de brújula, sobre un fondo blanco semitransparente.
    Requiere ax.set_aspect('equal') para que se vean perpendiculares.

    esquina  : 'superior-izquierda' | 'superior-derecha' |
               'inferior-izquierda' | 'inferior-derecha'
    frac     : largo de las flechas como fracción del ancho del gráfico.
    rotacion : grados para girar el conjunto (+ = antihorario), por si el
               Norte no coincide con +Y.
    """
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    L = frac * (x1 - x0)  # largo de cada flecha (unidades de datos)
    w = 0.13 * L  # semi-ancho de la flecha
    notch = 0.17 * L  # concavidad de la base (efecto aguja)
    m = 3 * L  # margen desde el borde

    ox = x0 + m * 0.7 if 'izquierda' in esquina else x1 - m
    oy = y0 + m if 'inferior' in esquina else y1 - m
    o = np.array([ox, oy])

    th = np.deg2rad(rotacion)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    rot = lambda p: o + R @ (np.asarray(p, float) - o)  # gira alrededor de o

    def flecha(ang, etiqueta, relleno):
        a = np.deg2rad(ang)
        u = np.array([np.cos(a), np.sin(a)])  # dirección
        p = np.array([-np.sin(a), np.cos(a)])  # perpendicular
        tip, izq = rot(o + u * L), rot(o - p * w)
        der, hue = rot(o + p * w), rot(o + u * notch)
        etq = rot(o + u * (L + 0.32 * L))
        ax.add_patch(
            Polygon([tip, izq, hue],
                    facecolor='white',
                    edgecolor='black',
                    lw=0.8,
                    zorder=8))
        ax.add_patch(
            Polygon([tip, der, hue],
                    facecolor=relleno,
                    edgecolor='black',
                    lw=0.8,
                    zorder=8))
        ax.text(*etq,
                etiqueta,
                ha='center',
                va='center',
                fontsize=8,
                fontweight='bold',
                zorder=10)
        return [tip, izq, der, etq]

    pts = np.array(flecha(90, 'N', 'black'))
    pad = 0.5 * L  # fondo semitransparente
    bx0, by0 = pts.min(0) - pad
    bx1, by1 = pts.max(0) + pad
    ax.add_patch(
        FancyBboxPatch((bx0, by0),
                       bx1 - bx0,
                       by1 - by0,
                       boxstyle=f'round,pad=0,rounding_size={0.28*L}',
                       facecolor='white',
                       edgecolor='black',
                       lw=0.8,
                       alpha=0.65,
                       zorder=7))

    ax.set_xlim(x0, x1)  # conservar límites
    ax.set_ylim(y0, y1)


archivo = rutas.HINCAS
df = pd.read_excel(archivo, sheet_name='Hincas', skiprows=26)
df.drop(columns=['Unnamed: 0', 'Unnamed: 1'], inplace=True)
# Asumimos que la columna de mesa es la primera del df
col_mesa = df.columns[0]  # ajustá si tiene otro nombre

x_min = df['COORDENADA X'].min()
y_min = df['COORDENADA Y'].min()
df['COORDENADA X'] = df['COORDENADA X'] - x_min
df['COORDENADA Y'] = df['COORDENADA Y'] - y_min

numero = df[col_mesa].str.extract(r'TRK-01-(\d{3})')[0]
# df = df[(df[col_mesa].str.startswith('TRK-01')) & (numero.notna()) &
#         (numero.astype(float) <= 80) & (numero.astype(float) >= 70)]

# --- una sola vez, arriba del script ---
plt.rcParams.update({
    'font.family': 'Liberation Serif',
    'mathtext.fontset': 'stix',
    'axes.labelsize': 8,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'legend.fontsize': 7,
    'figure.dpi': 300,
})

# --- reemplaza desde 'fig, ax = ...' ---
fig, ax = plt.subplots(figsize=(3.5, 4.3), constrained_layout=True)

for mesa, grupo in df.groupby(col_mesa):
    x = grupo['COORDENADA X'].values
    y = grupo['COORDENADA Y'].values
    if mesa in ('TRK-01-040-A', 'TRK-02-077-A'):
        ax.plot(x,
                y,
                color='red',
                linewidth=1.2,
                alpha=0.9,
                label='Mesa con piranómetro inclinado'
                if mesa == 'TRK-01-040-A' else None)
    else:
        ax.plot(x,
                y,
                color='#5E5E5E',
                linewidth=0.5,
                alpha=0.7,
                label='Mesas con módulos' if mesa == 'TRK-01-041-A' else None)

ax.scatter([112, 260.6], [193.7, 239.1],
           color='#E1A730',
           s=25,
           zorder=5,
           label='Piranómetro horizontal')

ax.annotate('EM1', (90, 202), fontsize=7)
ax.annotate('EM2', (239, 222), fontsize=7)

ax.legend(loc='lower right',
          framealpha=0.9,
          facecolor='white',
          edgecolor='0.7',
          borderaxespad=0.4)
ax.set_xlabel('Coordenada Este (m)')  # o 'X (m)'
ax.set_ylabel('Coordenada Norte (m)')  # o 'Y (m)'
ax.set_aspect('equal')
ax.grid(True, alpha=0.2, linewidth=0.4)
agregar_norte(ax)

fig.savefig(rutas.carpeta(rutas.IMAGENES / 'topologia') /
            'plant_layout_transparent.png',
            dpi=300,
            transparent=True)
plt.show()
