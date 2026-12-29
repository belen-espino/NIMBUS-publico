"""
Slide 2 — Spatial representativeness of point sensors.

Three panels (t1, t2, t3) of the plant seen from above, with a few cartoon
clouds drifting west to east. Built on the plant-layout script: it reads the
real pile coordinates when the Excel file is available, and falls back to a
schematic layout otherwise.

Run locally (with ./Datos/... in place) to get the real table geometry.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas


import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch
import matplotlib.patheffects as pe

# ---------------------------------------------------------------- parameters
EXCEL = rutas.HINCAS
TRANSPARENTE = True  # True: fondo transparente · False: fondo blanco
TEMA = 'claro'  # 'claro': tinta oscura (slide claro)
# 'oscuro': tinta clara (slide de fondo oscuro)

EM1 = (112.0, 193.7)
EM2 = (260.6, 239.1)

C_PY = '#E1A730'  # horizontal pyranometer (same as Fig. 1)
C_TABLE = '#5E5E5E'
C_CLOUD_EDGE = '#6E7A8C'
C_SHADOW = '#6E7A8C'

if TEMA == 'oscuro':
    TINTA, HALO = '#EDEFF2', '#1B2434'
    C_CLOUD_EDGE = '#AFBBCC'
    C_SHADOW = '#C3CEDC'
    NORTE = dict(linea='#EDEFF2',
                 relleno='#EDEFF2',
                 hueco='#1B2434',
                 caja='#1B2434')
else:
    TINTA, HALO = '#050505', 'white'
    NORTE = dict(linea='black', relleno='black', hueco='white', caja='white')

# Cloud shadows at t1, as (x, y, size). They drift east by DRIFT each panel.
CLOUDS = [
    (112.0, 182.0, 39.0, 3),  # over EM1 at t1
    (137.0, 243.0, 38.0, 7),  # over EM2 at t3
    (42.0, 352.0, 43.0, 11),  # never near a station, just adds sky
]
DRIFT = 62.0  # metres of drift between panels

RECORTAR = 2  # bandas de mesas a quitar por el sur (0 = planta entera)
X_INF, X_SUP = -18.0, 363.0
Y_SUP = 448.0


# ------------------------------------------------------------- north arrow
def agregar_norte(ax, esquina='superior-izquierda', frac=0.09, rotacion=0):
    """Compass needle on a semi-transparent white box (from the layout script)."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    L = frac * (x1 - x0)
    w = 0.13 * L
    notch = 0.17 * L
    m = 3 * L

    ox = x0 + m * 0.7 if 'izquierda' in esquina else x1 - m
    oy = y0 + m if 'inferior' in esquina else y1 - m
    o = np.array([ox, oy])

    th = np.deg2rad(rotacion)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    rot = lambda p: o + R @ (np.asarray(p, float) - o)

    def flecha(ang, etiqueta, relleno):
        a = np.deg2rad(ang)
        u = np.array([np.cos(a), np.sin(a)])
        p = np.array([-np.sin(a), np.cos(a)])
        tip, izq = rot(o + u * L), rot(o - p * w)
        der, hue = rot(o + p * w), rot(o + u * notch)
        etq = rot(o + u * (L + 0.32 * L))
        ax.add_patch(
            Polygon([tip, izq, hue],
                    facecolor=NORTE['hueco'],
                    edgecolor=NORTE['linea'],
                    lw=0.8,
                    zorder=11))
        ax.add_patch(
            Polygon([tip, der, hue],
                    facecolor=relleno,
                    edgecolor=NORTE['linea'],
                    lw=0.8,
                    zorder=11))
        ax.text(*etq,
                etiqueta,
                ha='center',
                va='center',
                color=TINTA,
                fontsize=14,
                fontweight='bold',
                zorder=12)
        return [tip, izq, der, etq]

    pts = np.array(flecha(90, 'N', NORTE['relleno']))
    pad = 0.5 * L
    bx0, by0 = pts.min(0) - pad
    bx1, by1 = pts.max(0) + pad
    ax.add_patch(
        FancyBboxPatch((bx0, by0),
                       bx1 - bx0,
                       by1 - by0,
                       boxstyle=f'round,pad=0,rounding_size={0.28*L}',
                       facecolor=NORTE['caja'],
                       edgecolor=NORTE['linea'],
                       lw=0.8,
                       alpha=0.55,
                       zorder=10))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)


# ----------------------------------------------------------------- layout
def tablas_desde_excel(archivo=EXCEL):
    """Real table geometry from the pile-coordinate workbook."""
    df = pd.read_excel(archivo, sheet_name='Hincas', skiprows=26)
    df.drop(columns=['Unnamed: 0', 'Unnamed: 1'], inplace=True)
    col_mesa = df.columns[0]
    df['COORDENADA X'] -= df['COORDENADA X'].min()
    df['COORDENADA Y'] -= df['COORDENADA Y'].min()
    return [(g['COORDENADA X'].values, g['COORDENADA Y'].values)
            for _, g in df.groupby(col_mesa)]


def tablas_esquematicas():
    """Stand-in layout matching Fig. 1 when the workbook is not at hand."""
    bloques = [(2, 56), (66, 110), (134, 180), (205, 286), (296, 340),
               (360, 424)]
    paso = 2.7
    tablas = []
    for y0, y1 in bloques:
        for x in np.arange(4.0, 344.0, paso):
            if y0 < 190 and 84.0 < x < 120.0 and y1 > 170:
                y1_ = 181.0  # short rows near the EM1 corridor
            else:
                y1_ = y1
            tablas.append((np.array([x, x]), np.array([y0, y1_])))
    return tablas


def cargar_tablas():
    try:
        tablas = tablas_desde_excel()
        print(f'Layout: real coordinates ({len(tablas)} tables)')
        return tablas
    except Exception as exc:
        print(f'Layout: schematic stand-in ({type(exc).__name__}) '
              f'— run with the workbook for the real tables')
        return tablas_esquematicas()


def bandas_de_mesas(tablas, tol=5.0):
    """Bands of tables from south to north, split at the service corridors."""
    tramos = sorted((float(np.min(y)), float(np.max(y))) for _, y in tablas)
    bandas = []
    y0, y1 = tramos[0]
    for a, b in tramos[1:]:
        if a > y1 + tol:
            bandas.append((y0, y1))
            y0, y1 = a, b
        else:
            y1 = max(y1, b)
    bandas.append((y0, y1))
    return bandas


def recortar_sur(tablas, n, margen=12.0):
    """Drop the n southernmost bands; give back the tables and the new y limit."""
    if n <= 0:
        return tablas, -18.0
    bandas = bandas_de_mesas(tablas)
    if n >= len(bandas):
        raise ValueError(f'se pidieron {n} bandas y solo hay {len(bandas)}')
    corte = bandas[n][0] - margen
    print(f'Recorte: {n} de {len(bandas)} bandas · y >= {corte:.0f} m')
    return [(x, y) for x, y in tablas if np.max(y) > corte], corte


# ------------------------------------------------------------------ clouds
def _partes(seed):
    """Cloud silhouette: bumps on top, flat base. Units of the cloud size."""
    rng = np.random.default_rng(seed)
    bultos = [(-0.62, -0.02, 0.38), (-0.18, 0.20, 0.50), (0.30, 0.10, 0.43),
              (0.72, -0.04, 0.33)]
    bultos = [(bx + rng.uniform(-0.05, 0.05), by + rng.uniform(-0.04, 0.06),
               r * rng.uniform(0.90, 1.12)) for bx, by, r in bultos]
    base = (-0.84, 0.86, -0.30, -0.02)  # x0, x1, y0, y1
    return bultos, base


def _dentro(X, Y, cx, cy, s, seed):
    """Positive inside the cloud: exact union of the bumps and the base."""
    bultos, (bx0, bx1, by0, by1) = _partes(seed)
    f = np.minimum.reduce([
        X - (cx + bx0 * s), (cx + bx1 * s) - X, Y - (cy + by0 * s),
        (cy + by1 * s) - Y
    ])
    for bx, by, r in bultos:
        d = np.hypot(X - (cx + bx * s), Y - (cy + by * s))
        f = np.maximum(f, r * s - d)
    return f


def dibujar_nube(ax, cx, cy, s, seed):
    """One cloud and the shade it throws on the plant, as a single shape."""
    gx = np.linspace(cx - 1.5 * s, cx + 1.5 * s, 520)
    gy = np.linspace(cy - 1.0 * s, cy + 1.1 * s, 420)
    X, Y = np.meshgrid(gx, gy)
    F = _dentro(X, Y, cx, cy, s, seed)
    ax.contourf(X,
                Y,
                F,
                levels=[0.0, 1e9],
                colors=[C_SHADOW],
                alpha=0.24,
                zorder=4)
    ax.contour(X,
               Y,
               F,
               levels=[0.0],
               colors=[C_CLOUD_EDGE],
               linewidths=1.5,
               zorder=6)


def sombreado(x, y, nubes):
    """True when (x, y) falls under a cloud."""
    return any(
        _dentro(np.array([[x]]), np.array([[y]]), cx, cy, s, seed)[0, 0] >= 0
        for cx, cy, s, seed in nubes)


# -------------------------------------------------------------------- style
plt.rcParams.update({
    'font.family': 'Liberation Serif',
    'mathtext.fontset': 'stix',
    'axes.labelsize': 16,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'figure.dpi': 300,
    'text.color': TINTA,
    'axes.labelcolor': TINTA,
    'axes.edgecolor': TINTA,
    'xtick.color': TINTA,
    'ytick.color': TINTA,
})

tablas = cargar_tablas()
tablas, Y_INF = recortar_sur(tablas, RECORTAR)

ANCHO = 13.33
panel = (ANCHO - 1.2) / 3  # usable width of one panel
ALTO = panel * (Y_SUP - Y_INF) / (X_SUP - X_INF) + 1.35

fig, axes = plt.subplots(1, 3, figsize=(ANCHO, ALTO), constrained_layout=True)

for k, ax in enumerate(axes):
    nubes = [(cx + DRIFT * k, cy, s, seed) for cx, cy, s, seed in CLOUDS]

    for x, y in tablas:
        ax.plot(x,
                y,
                color=C_TABLE if TEMA == 'claro' else '#9AA6B6',
                linewidth=0.5,
                alpha=0.7,
                zorder=2)

    for cx, cy, s, seed in nubes:
        dibujar_nube(ax, cx, cy, s, seed)

    ax.scatter([EM1[0], EM2[0]], [EM1[1], EM2[1]],
               color=C_PY,
               s=70,
               edgecolors='#3D2C06',
               linewidths=1.0,
               zorder=9)
    halo = [pe.withStroke(linewidth=3.2, foreground=HALO)]
    ax.annotate('EM1', (EM1[0] - 14, EM1[1] + 10),
                fontsize=16,
                ha='right',
                va='bottom',
                zorder=10,
                path_effects=halo)
    ax.annotate('EM2', (EM2[0] - 14, EM2[1] + 10),
                fontsize=16,
                ha='right',
                va='bottom',
                zorder=10,
                path_effects=halo)

    ax.set_xlim(X_INF, X_SUP)
    ax.set_ylim(Y_INF, Y_SUP)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2, linewidth=0.4, color=TINTA)
    ax.set_xlabel('Easting (m)')
    if k == 0:
        ax.set_ylabel('Northing (m)')
        agregar_norte(ax, esquina='superior-derecha', frac=0.07)
    else:
        ax.tick_params(labelleft=False)

    ax.set_title(f'$t_{k+1}$', fontsize=26, pad=12)

    print(f't{k+1}: EM1 {"shaded" if sombreado(*EM1, nubes) else "clear "} | '
          f'EM2 {"shaded" if sombreado(*EM2, nubes) else "clear "}')

DIR_IMG = rutas.carpeta(rutas.IMAGENES / 'recurso_solar' / 'urucon')
for nombre in (DIR_IMG / 'slide2_paneles.pdf', DIR_IMG / 'slide2_paneles.png',
               DIR_IMG / 'slide2_paneles.svg'):
    if TRANSPARENTE:
        fig.savefig(nombre, transparent=True)
    else:
        fig.savefig(nombre, facecolor='white')
print('saved: slide2_paneles.pdf / .png / .svg')
