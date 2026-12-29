"""
Mapa eléctrico de la planta: mesas coloreadas por inversor y por centro de
transformación (CT), con la misma estética que el mapa de topología.

Genera dos figuras en IMAGENES/topologia:
    plant_layout_inverters.png  -> mesas coloreadas por inversor
    plant_layout_ct.png         -> mesas coloreadas por CT
    plant_layout_ct_inverters.png -> por CT, con un subtono por inversor

Coordenadas relativas (se resta el mínimo de X e Y), igual que en el mapa
de topología, para no exponer la ubicación de la planta.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, FancyBboxPatch

# ---------------------------------------------------------------------------
# Datos eléctricos
# ---------------------------------------------------------------------------
# Mesas conectadas a cada inversor ('CT-INV'), según el plano de ubicación de
# strings. Las mesas se escriben sin el prefijo 'TRK-'.
# Algunas mesas tienen un string de cada inversor: llevan ':N' (mitad norte)
# o ':S' (mitad sur) y aparecen en los dos inversores.
ASIGNACION = {
    '1-01': ('01-001-A 01-002-A 01-003-A 01-004-A 01-005-A '
             '01-006-A 01-007-A 01-008-A'),
    '1-02': ('01-007-B 01-008-B 01-009-A 01-009-B 01-010-A '
             '01-010-B:S 01-011-A 01-012-A'),
    '1-03': ('01-010-B:N 01-011-B 01-012-B 01-013-A 01-013-B '
             '01-014-A 01-014-B 01-015-A 01-015-B:S'),
    '1-04': ('01-015-B:N 01-016-A 01-016-B 01-017-A 01-017-B '
             '01-018-A 01-018-B 01-019-A 01-020-A'),
    '1-05': ('01-019-B 01-020-B 01-021-A 01-021-B 01-022-A '
             '01-022-B 01-023-A 01-024-A'),
    '1-06': ('01-023-B 01-024-B 01-025-A 01-025-B 01-026-A '
             '01-026-B 01-027-A 01-028-A'),
    '1-07': ('01-029-A 01-030-A 01-031-A 01-031-B 01-032-A '
             '01-032-B 01-033-A 01-034-A 01-035-A 01-035-B'),
    '1-08': ('01-036-A 01-037-A 01-038-A 01-039-A 01-040-A '
             '01-041-A 01-042-A 01-043-A 01-044-A:S'),
    '1-09': ('01-042-B 01-043-B 01-044-A:N 01-044-B 01-045-A '
             '01-045-B 01-046-A 01-046-B 01-047-A'),
    '1-10': ('01-047-B 01-048-A 01-048-B 01-049-A 01-049-B '
             '01-050-A 01-050-B 01-051-A'),
    '1-11': ('01-051-B 01-052-A 01-052-B 01-053-A 01-053-B '
             '01-054-A 01-054-B:S 01-055-A 01-056-A'),
    '1-12': ('01-054-B:N 01-055-B 01-056-B 01-057-A 01-057-B '
             '01-058-A 01-058-B 01-059-A 01-059-B'),
    '1-13': ('01-060-A 01-060-B 01-061-A 01-061-B 01-062-A '
             '01-062-B 01-063-A:N 01-064-A 01-065-A'),
    '1-14': ('01-066-A 01-067-A 01-068-A 01-069-A 01-070-A '
             '01-071-A 01-072-A:N 01-073-A 01-074-A'),
    '1-15': ('01-072-A:S 01-072-B 01-073-B 01-074-B 01-075-A '
             '01-076-A 01-077-A 01-077-B'),
    '1-16': ('01-075-B 01-076-B 01-078-A 01-078-B 01-079-A '
             '01-079-B 01-080-A 01-080-B'),
    '1-17': ('01-081-A 01-081-B 01-082-A 01-082-B 01-083-A '
             '01-083-B 01-084-A 01-085-A 01-086-A:S'),
    '1-18': ('01-084-B 01-085-B 01-086-A:N 01-086-B 01-087-A '
             '01-087-B 01-088-A 01-089-A'),
    '1-19': ('01-088-B 01-089-B 01-090-A 01-090-B 01-091-A '
             '01-091-B 01-092-A 01-092-B'),
    '1-20': ('01-093-A 01-093-B 01-094-A 01-094-B 01-095-A '
             '01-095-B 01-096-A 01-097-A'),
    '1-21': ('01-096-B 01-097-B 01-098-A 01-098-B 01-099-A '
             '01-099-B:S 01-100-A 01-101-A'),
    '1-22': ('01-099-B:N 01-100-B 01-101-B 01-102-A 01-102-B '
             '01-103-A 01-103-B 01-104-A 01-104-B:S'),
    '1-23': ('01-104-B:N 01-105-A 01-105-B 01-106-A 01-106-B '
             '01-107-A 01-107-B 01-108-A'),
    '1-24': ('01-108-B 01-109-A 01-109-B 01-110-A 01-110-B '
             '01-111-A 01-112-A 01-113-A'),
    '1-25': ('01-111-B 01-112-B 01-113-B 01-114-A 01-115-A '
             '01-115-B 01-116-A 01-116-B'),
    '2-01': ('01-063-A:S 01-063-B 01-064-B 01-065-B 02-001-A '
             '02-002-A 02-002-B 02-003-A 02-003-B'),
    '2-02': ('02-001-B 02-004-A 02-004-B 02-005-A 02-005-B '
             '02-006-A 02-006-B 02-009-A'),
    '2-03': ('02-007-A 02-007-B 02-008-A 02-008-B 02-009-B '
             '02-010-A 02-011-A 02-012-A 02-012-B:N'),
    '2-04': ('02-010-B 02-011-B 02-012-B:S 02-013-A 02-013-B:N '
             '02-014-A 02-014-B 02-015-A 02-015-B'),
    '2-05': ('02-013-B:S 02-016-A 02-016-B 02-017-A 02-017-B '
             '02-018-A 02-018-B 02-021-A'),
    '2-06': ('02-019-A 02-019-B 02-020-A 02-020-B 02-021-B '
             '02-022-A 02-023-A 02-024-A'),
    '2-07': ('02-022-B 02-023-B 02-024-B 02-025-A 02-026-A '
             '02-026-B 02-027-A 02-027-B'),
    '2-08': ('02-025-B 02-028-A 02-028-B 02-029-A 02-029-B '
             '02-030-A 02-030-B 02-033-A:N'),
    '2-09': ('02-031-A 02-031-B 02-032-A 02-032-B 02-033-A:S '
             '02-033-B 02-034-A:N 02-035-A 02-036-A'),
    '2-10': ('02-034-A:S 02-034-B 02-035-B 02-036-B 02-037-A '
             '02-038-A 02-039-A 02-039-B'),
    '2-11': ('02-037-B 02-038-B 02-040-A 02-041-A 02-042-A '
             '02-043-A 02-044-A 02-045-A'),
    '2-12': ('01-114-B 02-046-A 02-046-B 02-047-A 02-047-B '
             '02-048-A 02-048-B 02-051-A:N'),
    '2-13': ('02-049-A 02-049-B 02-050-A 02-050-B 02-051-A:S '
             '02-051-B 02-052-A:N 02-053-A 02-054-A'),
    '2-14': ('02-052-A:S 02-052-B 02-053-B 02-054-B 02-055-A '
             '02-056-A 02-056-B 02-057-A 02-057-B'),
    '2-15': ('02-055-B 02-058-A 02-058-B 02-059-A 02-059-B '
             '02-060-A 02-060-B 02-063-A'),
    '2-16': ('02-061-A 02-061-B 02-062-A 02-062-B 02-063-B '
             '02-064-A 02-065-A 02-066-A 02-066-B:N'),
    '2-17': ('02-064-B 02-065-B 02-066-B:S 02-067-A 02-068-A '
             '02-069-A 02-069-B 02-070-A 02-070-B'),
    '2-18': ('02-071-A 02-071-B 02-072-A 02-072-B 02-073-A '
             '02-073-B 02-074-A 02-075-A 02-076-A:S'),
    '2-19': ('02-074-B 02-075-B 02-076-A:N 02-076-B 02-077-A '
             '02-077-B 02-078-A 02-078-B 02-079-A 02-079-B'),
    '2-20': ('02-080-A 02-081-A 02-082-A 02-082-B 02-083-A '
             '02-083-B 02-084-A 02-085-A'),
    '2-21': ('02-084-B 02-085-B 02-086-A 02-086-B 02-087-A '
             '02-087-B:S 02-088-A 02-089-A'),
    '2-22': ('02-087-B:N 02-088-B 02-089-B 02-090-A 02-090-B '
             '02-091-A 02-091-B 02-092-A 02-092-B:S'),
    '2-23': ('02-092-B:N 02-093-A 02-093-B 02-094-A 02-094-B '
             '02-095-A 02-095-B 02-096-A'),
    '2-24': ('02-096-B 02-097-A 02-097-B 02-098-A 02-098-B '
             '02-099-A 02-099-B:S 02-100-A 02-101-A'),
    '2-25': ('02-099-B:N 02-100-B 02-101-B 02-102-A 02-103-A '
             '02-104-A 02-105-A 02-106-A 02-107-A'),
}

# Centros de transformación, en coordenadas relativas (m), mismo origen que
# las mesas (mínimo de COORDENADA X / COORDENADA Y del Excel de hincas).
CENTROS_TRANSFORMACION = {
    'CT1': (93.4, 201.6),
    'CT2': (253.2, 230.1),
}

# Paleta de la presentación
AZUL_PANEL = '#0F2A44'
AZUL_ACERO = '#2F5D8A'
CELESTE_CIELO = '#8DB4D6'
NARANJA_ATARDECER = '#F28C28'
DORADO_SOL = '#F5C451'

# Mapa por inversor: los colores se usan en orden de preferencia, así que
# con esta planta alcanzan los tres azules para que dos inversores vecinos
# nunca compartan color; el dorado queda de reserva por si hiciera falta.
# Para más variedad: balancear=True en colorear_inversores (reparte los
# cuatro por igual) y/o agregar NARANJA_ATARDECER a la lista.
PALETA_INVERSORES = [AZUL_ACERO, CELESTE_CIELO, AZUL_PANEL, DORADO_SOL]
COLOR_CT = {'CT1': AZUL_ACERO, 'CT2': NARANJA_ATARDECER}

# Mapa combinado CT + inversor: subtonos del color de cada CT. El orden es de
# preferencia (el cuarto tono sólo se usa si hiciera falta).
TONOS_CT = {
    'CT1': [AZUL_ACERO, CELESTE_CIELO, AZUL_PANEL, '#5E88B0'],
    'CT2': [NARANJA_ATARDECER, '#F9C28F', '#B4600F', '#F5A85C'],
}
COLOR_SIN_ASIGNAR = '#9A9DA3'

# Formatos de salida. El SVG es vectorial: en PowerPoint (Insertar > Imágenes)
# se ve nítido a cualquier tamaño. El PNG queda como respaldo, a 600 dpi.
FORMATOS = ('svg', 'png')
DPI_PNG = 600



def agregar_norte(ax, esquina='superior-izquierda', frac=0.09, rotacion=0):
    """
    Indicador de orientación: flecha N estilo aguja de brújula, sobre un
    fondo blanco semitransparente.
    Requiere ax.set_aspect('equal').

    esquina  : 'superior-izquierda' | 'superior-derecha' |
               'inferior-izquierda' | 'inferior-derecha'
    frac     : largo de la flecha como fracción del ancho del gráfico.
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
        ax.add_patch(Polygon([tip, izq, hue], facecolor='white',
                             edgecolor='black', lw=0.8, zorder=8))
        ax.add_patch(Polygon([tip, der, hue], facecolor=relleno,
                             edgecolor='black', lw=0.8, zorder=8))
        ax.text(*etq, etiqueta, ha='center', va='center', fontsize=8,
                fontweight='bold', zorder=10)
        return [tip, izq, der, etq]

    pts = np.array(flecha(90, 'N', 'black'))
    pad = 0.5 * L  # fondo semitransparente
    bx0, by0 = pts.min(0) - pad
    bx1, by1 = pts.max(0) + pad
    ax.add_patch(
        FancyBboxPatch((bx0, by0), bx1 - bx0, by1 - by0,
                       boxstyle=f'round,pad=0,rounding_size={0.28*L}',
                       facecolor='white', edgecolor='black', lw=0.8,
                       alpha=0.65, zorder=7))

    ax.set_xlim(x0, x1)  # conservar límites
    ax.set_ylim(y0, y1)


def asignacion_por_mesa():
    """{'TRK-..': [(inversor, mitad)]}, mitad = None | 'N' | 'S'."""
    out = {}
    for inv, mesas in ASIGNACION.items():
        for tok in mesas.split():
            mesa, _, mitad = tok.partition(':')
            out.setdefault('TRK-' + mesa, []).append((inv, mitad or None))
    return out


def armar_segmentos(df, col_mesa):
    """
    Un segmento por mesa (o dos, si la mesa está repartida entre dos
    inversores). Columnas: x, ya, yb, inv, ct.
    """
    asig = asignacion_por_mesa()
    filas, faltan = [], []
    for mesa, g in df.groupby(col_mesa):
        x = g['COORDENADA X'].mean()
        ya, yb = g['COORDENADA Y'].min(), g['COORDENADA Y'].max()
        ym = 0.5 * (ya + yb)
        partes = asig.get(mesa)
        if not partes:
            faltan.append(mesa)
            filas.append((mesa, x, ya, yb, None))
            continue
        for inv, mitad in partes:
            y_ini, y_fin = {None: (ya, yb), 'S': (ya, ym), 'N': (ym, yb)}[mitad]
            filas.append((mesa, x, y_ini, y_fin, inv))
    if faltan:
        print(f'Aviso: {len(faltan)} mesas sin inversor asignado '
              f'(se dibujan en gris): {faltan[:5]}...')
    seg = pd.DataFrame(filas, columns=['mesa', 'x', 'ya', 'yb', 'inv'])
    seg['ct'] = seg['inv'].map(lambda s: f'CT{s[0]}' if s else None)
    return seg


def colorear_inversores(seg, paleta=PALETA_INVERSORES, dx_vecino=5.5,
                        dy_vecino=20.0, balancear=False):
    """
    Coloreo de grafos (DSatur): inversores vecinos en el plano nunca
    comparten color. Dos inversores son vecinos si tienen mesas en filas
    contiguas que se solapan en Y, o en la misma fila separadas por un
    pasillo o el camino central (< dy_vecino).
    balancear=False: usa el primer color libre de la paleta (predominan los
    primeros). balancear=True: reparte los colores en partes iguales.
    """
    s = seg.dropna(subset=['inv']).reset_index(drop=True)
    x, ya, yb, inv = (s[c].to_numpy() for c in ('x', 'ya', 'yb', 'inv'))
    dx = np.abs(x[:, None] - x[None, :])
    solape = np.minimum(yb[:, None], yb[None, :]) - np.maximum(ya[:, None], ya[None, :])
    vecino = ((dx <= dx_vecino) & (solape > -1e-6)) | \
             ((dx < 0.5) & (solape > -dy_vecino))
    vecinos = {k: set() for k in np.unique(inv)}
    for i, j in zip(*np.nonzero(vecino)):
        if inv[i] != inv[j]:
            vecinos[inv[i]].add(inv[j])

    color, uso = {}, {c: 0 for c in paleta}
    while len(color) < len(vecinos):
        # el inversor con más colores distintos entre sus vecinos ya pintados
        k = max((k for k in vecinos if k not in color),
                key=lambda k: (len({color[v] for v in vecinos[k] if v in color}),
                               len(vecinos[k]), k))
        prohibidos = {color[v] for v in vecinos[k] if v in color}
        libres = [c for c in paleta if c not in prohibidos]
        if not libres:
            raise RuntimeError('La paleta no alcanza para separar vecinos.')
        c = (min(libres, key=lambda c: (uso[c], paleta.index(c)))
             if balancear else libres[0])
        color[k] = c
        uso[c] += 1
    return color


def dibujar_base(ax, seg, color_de, lw=1.0):
    for _, r in seg.iterrows():
        c = color_de(r)
        ax.plot([r.x, r.x], [r.ya, r.yb],
                color=c or COLOR_SIN_ASIGNAR,
                linewidth=lw if c else 0.5,
                alpha=1.0 if c else 0.7,
                solid_capstyle='butt')


def dibujar_ct(ax):
    xs, ys = zip(*CENTROS_TRANSFORMACION.values())
    ax.scatter(xs, ys, marker='s', s=22, color=AZUL_PANEL, edgecolor='white',
               linewidth=0.6, zorder=6)
    for nombre, (x, y) in CENTROS_TRANSFORMACION.items():
        ax.annotate(nombre, (x, y), xytext=(4, 3), textcoords='offset points',
                    fontsize=7, zorder=6,
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                              edgecolor='none', alpha=0.8))
    return Line2D([], [], linestyle='none', marker='s', markersize=4.5,
                  color=AZUL_PANEL, markeredgecolor='white', markeredgewidth=0.6)


def terminar(ax, handles, labels, handler_map=None):
    ax.legend(handles, labels, handler_map=handler_map, loc='lower right',
              handlelength=2.6,
              framealpha=0.9, facecolor='white', edgecolor='0.7',
              borderaxespad=0.4)
    ax.set_xlabel('Coordenada Este (m)')
    ax.set_ylabel('Coordenada Norte (m)')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2, linewidth=0.4)
    agregar_norte(ax)


def guardar(fig, salida):
    for ext in FORMATOS:
        fig.savefig(Path(salida).with_suffix('.' + ext), dpi=DPI_PNG,
                    transparent=True)


def figura_inversores(seg, salida):
    colores = colorear_inversores(seg)
    fig, ax = plt.subplots(figsize=(3.5, 4.3), constrained_layout=True)
    dibujar_base(ax, seg, lambda r: colores.get(r.inv))
    h_ct = dibujar_ct(ax)
    # una sola entrada genérica: muestra de los colores usados, en una línea
    usados = [c for c in PALETA_INVERSORES if c in colores.values()]
    muestra = tuple(Line2D([], [], color=c, linewidth=2.2,
                           solid_capstyle='butt') for c in usados)
    terminar(ax, [muestra, h_ct],
             ['Mesas coloreadas por inversor', 'Centro de transformación'],
             handler_map={tuple: HandlerTuple(ndivide=None, pad=0)})
    guardar(fig, salida)
    return fig


def figura_ct(seg, salida):
    fig, ax = plt.subplots(figsize=(3.5, 4.3), constrained_layout=True)
    dibujar_base(ax, seg, lambda r: COLOR_CT.get(r.ct))
    h_ct = dibujar_ct(ax)
    handles = [Line2D([], [], color=c, linewidth=2.2) for c in COLOR_CT.values()]
    labels = [f'Mesas {ct}' for ct in COLOR_CT]
    terminar(ax, handles + [h_ct], labels + ['Centro de transformación'])
    guardar(fig, salida)
    return fig


def figura_ct_inversores(seg, salida):
    """Azul/naranja por CT y, dentro de cada CT, un subtono por inversor."""
    colores = {}
    for ct, tonos in TONOS_CT.items():
        colores.update(colorear_inversores(seg[seg['ct'] == ct], paleta=tonos))
    fig, ax = plt.subplots(figsize=(3.5, 4.3), constrained_layout=True)
    dibujar_base(ax, seg, lambda r: colores.get(r.inv))
    h_ct = dibujar_ct(ax)
    handles, labels = [], []
    for ct, tonos in TONOS_CT.items():
        usados = [c for c in tonos if c in colores.values()]
        handles.append(tuple(Line2D([], [], color=c, linewidth=2.2,
                                    solid_capstyle='butt') for c in usados))
        labels.append(f'Mesas {ct} (tonos por inversor)')
    terminar(ax, handles + [h_ct], labels + ['Centro de transformación'],
             handler_map={tuple: HandlerTuple(ndivide=None, pad=0)})
    guardar(fig, salida)
    return fig


if __name__ == '__main__':
    df = pd.read_excel(rutas.HINCAS, sheet_name='Hincas', skiprows=26)
    df.drop(columns=['Unnamed: 0', 'Unnamed: 1'], inplace=True)
    col_mesa = df.columns[0]  # 'MESA'
    df = df.dropna(subset=[col_mesa])

    df['COORDENADA X'] = df['COORDENADA X'] - df['COORDENADA X'].min()
    df['COORDENADA Y'] = df['COORDENADA Y'] - df['COORDENADA Y'].min()

    plt.rcParams.update({
        'font.family': 'Liberation Serif',
        'mathtext.fontset': 'stix',
        'axes.labelsize': 8,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 7,
        'figure.dpi': 300,
    })

    seg = armar_segmentos(df, col_mesa)
    carpeta = rutas.carpeta(rutas.IMAGENES / 'topologia')
    figura_inversores(seg, carpeta / 'plant_layout_inverters.png')
    figura_ct(seg, carpeta / 'plant_layout_ct.png')
    figura_ct_inversores(seg, carpeta / 'plant_layout_ct_inverters.png')
    plt.show()
