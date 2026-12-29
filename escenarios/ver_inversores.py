"""
Chequeo visual de la geometria de inversores (Datos/Datos_procesados/inversores_xy.csv).

Dibuja la planta tal como la ve el escenario 2 y verifica que la geometria
tenga sentido: 50 inversores, nombres unicos, huellas sin huecos ni
solapamientos raros, y el area por inversor coherente con la potencia
instalada.

Uso:
    python ver_inversores.py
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
from matplotlib.patches import Rectangle

# ==========================================================================
# CONFIGURACION EDITABLE
# ==========================================================================
RUTA_FIGURA = str(rutas.carpeta(rutas.IMAGENES / "escenarios" / "generacion") / "chequeo_inversores.png")

CERCO = (0.0, 0.0, 529.6, 459.3)  # x0, y0, ancho, alto [m], del plano general
DIR_NUBE = 90.0  # azimut de avance del borde de sombra
VEL_NUBE = 8.5  # m/s

RUTA_STRINGS = rutas.STRINGS_XY
RUTA_GEOMETRIA = rutas.INVERSORES_XY  # se regenera aca

MODULOS_POR_STRING = 36  # aprox, para el chequeo de densidad
POT_MODULO = {1: 555, 2: 550}  # Wp segun CT

COLOR_CT = {1: "#e8a33d", 2: "#5aa84f"}
CAMINO = 203.0  # y del camino central [m], solo dibujo
MARGEN = 2.2  # m, aire alrededor de cada bloque


# ==========================================================================
def cargar() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Lee las posiciones de string y deriva de ahi todo lo del inversor
    (numero de strings, CT, centroide, bloque). Asi no depende de que
    inversores_xy.csv traiga tal o cual columna: la fuente de verdad es
    strings_xy.csv.
    """
    st = pd.read_csv(RUTA_STRINGS)
    if "ct" not in st.columns:
        st["ct"] = st.inversor.str[0].astype(int)

    geo = (st.groupby("inversor").agg(ct=("ct", "first"),
                                      n_str=("string", "size"),
                                      x_m=("x_m", "mean"),
                                      y_m=("y_m", "mean"),
                                      x0=("x_m", "min"),
                                      x1=("x_m", "max"),
                                      y0=("y_m", "min"),
                                      y1=("y_m", "max")).reset_index())
    geo["ancho"] = geo.x1 - geo.x0
    geo["alto"] = geo.y1 - geo.y0
    geo["mitad"] = np.where(geo.y_m > st.y_m.mean(), "N", "S")
    geo["p_pico"] = (geo.n_str * MODULOS_POR_STRING * geo.ct.map(POT_MODULO))
    return geo, st


def verificar(geo: pd.DataFrame, st: pd.DataFrame) -> None:
    """Chequeos numericos que la figura no muestra bien."""
    print("=" * 62)
    print("CHEQUEO DE GEOMETRIA (desde el plano de ubicacion de strings)")
    print("=" * 62)
    print(f"strings               : {len(st)}")
    print(f"inversores            : {len(geo)}")
    esperados = {f"{ct}-{i:02d}" for ct in (1, 2) for i in range(1, 26)}
    print(
        f"faltantes             : {sorted(esperados - set(geo.inversor)) or 'ninguno'}"
    )
    print(
        f"inesperados           : {sorted(set(geo.inversor) - esperados) or 'ninguno'}"
    )
    print(
        f"por CT                : {geo.ct.value_counts().sort_index().to_dict()}"
    )
    print(f"bloques al N / al S   : {geo.mitad.value_counts().to_dict()}")
    print(f"strings por inversor  : {geo.n_str.min()}-{geo.n_str.max()} "
          f"(total {geo.n_str.sum()})")
    print()
    print(f"campo E-O             : {st.x_m.min():.1f} a {st.x_m.max():.1f} m "
          f"({st.x_m.max() - st.x_m.min():.0f} m)")
    print(f"campo N-S             : {st.y_m.min():.1f} a {st.y_m.max():.1f} m "
          f"({st.y_m.max() - st.y_m.min():.0f} m)")
    print(
        f"bloque por inversor   : {geo.ancho.median():.1f} x {geo.alto.median():.1f} m "
        f"(mediana)")
    print()
    print(f"potencia pico         : {geo.p_pico.sum()/1e6:.3f} MWp "
          f"({geo.n_str.sum() * MODULOS_POR_STRING} modulos)")
    area = (st.x_m.max() - st.x_m.min()) * (st.y_m.max() - st.y_m.min())
    print(f"densidad en el campo  : {geo.p_pico.sum()/area:.0f} Wp/m2 "
          f"(sobre {area/1e4:.1f} ha de envolvente)")
    print()
    # bloques anomalos
    chico = geo.nsmallest(3, "alto")[["inversor", "n_str", "ancho", "alto"]]
    print("bloques mas cortos en N-S (recortes reales del terreno):")
    print(chico.to_string(index=False))

    # retardo del frente
    az = np.deg2rad(DIR_NUBE)
    u = np.array([np.sin(az), np.cos(az)])
    s_inv = geo[["x_m", "y_m"]].to_numpy() @ u
    print()
    print(f"proyeccion sobre el eje de avance ({DIR_NUBE:.0f} deg): "
          f"{s_inv.max() - s_inv.min():.0f} m")
    print(f"retardo primer->ultimo inversor a {VEL_NUBE} m/s: "
          f"{(s_inv.max() - s_inv.min()) / VEL_NUBE:.0f} s")
    print("=" * 62)


def figura(geo: pd.DataFrame,
           st: pd.DataFrame,
           ruta: str = RUTA_FIGURA) -> None:
    fig, (ax, ax2) = plt.subplots(1,
                                  2,
                                  figsize=(15, 7),
                                  gridspec_kw={"width_ratios": [2.1, 1]})

    # ---------------- panel 1: planta ----------------
    ax.add_patch(
        Rectangle(CERCO[:2],
                  CERCO[2],
                  CERCO[3],
                  fill=False,
                  ec="0.4",
                  lw=1.2,
                  ls="--",
                  label="cerco"))

    # area de cada inversor, con borde punteado para separarlas entre si
    for _, f in geo.iterrows():
        ax.add_patch(
            Rectangle((f.x0 - MARGEN, f.y0 - MARGEN),
                      f.ancho + 2 * MARGEN,
                      f.alto + 2 * MARGEN,
                      fc=COLOR_CT[f.ct],
                      alpha=0.16,
                      ec="0.35",
                      lw=0.6,
                      ls=(0, (2.5, 1.8)),
                      zorder=2))
    ax.scatter(st.x_m,
               st.y_m,
               s=5,
               c=[COLOR_CT[int(i[0])] for i in st.inversor],
               zorder=4,
               label="string (36 mód.)")

    # nombre de cada inversor sobre el camino central, del lado que le toca
    for _, f in geo.iterrows():
        y = CAMINO + 4 if f.mitad == "N" else CAMINO - 4
        ax.annotate(f.inversor,
                    xy=(f.x_m, y),
                    fontsize=5.4,
                    rotation=90,
                    ha="center",
                    va="bottom" if f.mitad == "N" else "top",
                    color="0.15",
                    zorder=6)
    ax.axhline(CAMINO, color="0.45", lw=0.8, zorder=1)

    # flecha del frente de nube
    az = np.deg2rad(DIR_NUBE)
    u = np.array([np.sin(az), np.cos(az)])
    c = np.array([(st.x_m.max() + CERCO[2]) / 2, 330.0])  # zona libre al E
    ax.annotate("",
                xy=c + u * 60,
                xytext=c - u * 60,
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color="tab:red"))
    ax.text(c[0],
            c[1] + 12,
            f"frente de nube\n{VEL_NUBE} m/s — {DIR_NUBE:.0f}°",
            color="tab:red",
            fontsize=8.5,
            ha="center",
            va="bottom")

    for ct, col in COLOR_CT.items():
        ax.add_patch(
            Rectangle((0, 0),
                      0,
                      0,
                      fc=col,
                      alpha=0.35,
                      ec=col,
                      ls=(0, (2, 1.6)),
                      label=f"CT{ct}"))
    ax.set_xlabel("x [m]  (Este +)")
    ax.set_ylabel("y [m]  (Norte +)")
    ax.set_title("Huellas de módulos por inversor — Planta PV")
    ax.set_aspect("equal")
    ax.set_xlim(-15, CERCO[2] + 15)
    ax.set_ylim(-25, CERCO[3] + 25)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.95)
    ax.grid(alpha=0.15)

    # ---------------- panel 2: orden de llegada de la sombra ----------------
    s_inv = geo[["x_m", "y_m"]].to_numpy() @ u
    orden = np.argsort(s_inv)
    retardo = (s_inv - s_inv.min()) / VEL_NUBE
    ax2.barh(range(len(geo)),
             retardo[orden],
             color=[COLOR_CT[c] for c in geo.ct.to_numpy()[orden]],
             height=0.8)
    ax2.set_yticks(range(len(geo)))
    ax2.set_yticklabels(geo.inversor.to_numpy()[orden], fontsize=4.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("retardo respecto al primer inversor [s]")
    ax2.set_title(
        f"Orden de entrada en sombra\n(frente a {VEL_NUBE} m/s "
        f"hacia {DIR_NUBE:.0f}°)",
        fontsize=10)
    ax2.grid(axis="x", alpha=0.25)
    ax2.margins(y=0.005)

    fig.tight_layout()
    fig.savefig(ruta, dpi=140)
    geo.to_csv(RUTA_GEOMETRIA, index=False)
    print(f"geometria por inversor regenerada: {RUTA_GEOMETRIA}")
    print(f"figura guardada: {ruta}")


def main() -> None:
    geo, st = cargar()
    verificar(geo, st)
    figura(geo, st)


if __name__ == "__main__":
    main()
