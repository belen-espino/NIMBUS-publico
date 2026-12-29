#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analisis_estacional.py
======================
Análisis estacional y mensual de una planta fotovoltaica en Uruguay.
Reúne en un solo script dos análisis que comparten el criterio día/noche y las
mismas funciones de tablas y gráficas:

  1) Medidor: potencia activa exportada (referencia = límite de exportación).
  2) Inversores: potencia activa promedio de una muestra de inversores del año 2024
     (referencia = potencia nominal de cada inversor).

Discrimina el período nocturno utilizando la posición solar calculada mediante
pvlib con la condición de coseno del cenit: cos(z) >= 0.1219.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import LATdeg, LONdeg, EMPRESA

import argparse

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pvlib

from recurso_solar.utils.utils_general import calcular_metricas

# --------------------------------------------------------------------------- #
# Parámetros y constantes
# --------------------------------------------------------------------------- #
# Archivos de entrada
CARPETA_DATOS = rutas.DATOS_PROCESADOS
ARCHIVO_MEDIDOR = "potencia_activa_exportada.csv"
ARCHIVO_INVERSORES = "potencia_inversores.csv"
CARPETA_INVERSORES_2024 = rutas.DATOS / "Datos_2024"
DIR_CSV_DEFECTO = rutas.RESULTADOS / "planta_real" / "analisis_medidor"
DIR_GRAF_DEFECTO = rutas.IMAGENES / "planta_real" / "analisis_medidor"

# Ubicación y criterio día/noche
# Coordenadas de la planta (Datos/privado.json, vía config)
LATITUD_PLANTA = LATdeg  # Grados (sur negativo)
LONGITUD_PLANTA = LONdeg  # Grados (oeste negativo)
ZONA_HORARIA_UY = "America/Montevideo"
LIM_COSZ = 0.1219  # Coseno del cenit mínimo para considerar período diurno

# Medidor
UMBRAL_LIMITE = 0.99  # Umbral para evaluar potencia en el límite de exportación

# Inversores
POTENCIA_NOMINAL_INVERSOR = 215.0  # kW (nominal por inversor)
INVERSORES_SELECCIONADOS = ["1-14", "1-24", "2-20", "1-06", "2-01", "2-11"]

MESES_ES = [
    "Ene",
    "Feb",
    "Mar",
    "Abr",
    "May",
    "Jun",
    "Jul",
    "Ago",
    "Sep",
    "Oct",
    "Nov",
    "Dic",
]
ORDEN_ESTACIONES = ["Ver", "Oto", "Inv", "Pri"]
ESTACION_DE_MES = {
    12: "Ver",
    1: "Ver",
    2: "Ver",
    3: "Oto",
    4: "Oto",
    5: "Oto",
    6: "Inv",
    7: "Inv",
    8: "Inv",
    9: "Pri",
    10: "Pri",
    11: "Pri",
}

BANDAS_LIMITES = [-np.inf, 25, 50, 75, np.inf]
BANDAS_ETIQ = ["0 a 25 %", "25 a 50 %", "50 a 75 %", "75 % o más"]
BANDAS_COL = ["pct_0_25", "pct_25_50", "pct_50_75", "pct_75_mas"]
BANDAS_HORAS = [
    "horas_dia_0_25",
    "horas_dia_25_50",
    "horas_dia_50_75",
    "horas_dia_75_mas",
]
BANDAS_COLORES = ["#d9d9d9", "#fdd49e", "#fc8d59", "#b30000"]

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": True,  # borde completo
        "axes.spines.right": True,  # borde completo
        "font.size": 20,
        "legend.frameon": False,
    }
)


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def miles(x: float) -> str:
    """Aplica formato de miles con punto."""
    return f"{x:,.0f}".replace(",", ".")


def buscar_archivo(explicito: str | None, nombre_defecto: str) -> Path | None:
    """Devuelve la ruta explícita o, si no se indica, la de Datos/Datos_procesados."""
    p = Path(explicito).expanduser() if explicito else CARPETA_DATOS / nombre_defecto
    return p if p.exists() else None


class Salida:
    """Carpeta de salida: guarda CSV y rutas de gráficas, y lleva la lista de archivos."""

    def __init__(self, carpeta: str | None, excel_es: bool):
        if carpeta:  # carpeta de salida explícita: csv/ y graficas/ adentro
            self.raiz = Path(carpeta).expanduser().resolve()
            self.dir_csv = self.raiz / "csv"
            self.dir_graf = self.raiz / "graficas"
        else:
            self.raiz = rutas.RAIZ
            self.dir_csv = DIR_CSV_DEFECTO
            self.dir_graf = DIR_GRAF_DEFECTO
        self.dir_csv.mkdir(parents=True, exist_ok=True)
        self.dir_graf.mkdir(parents=True, exist_ok=True)
        self.excel_es = excel_es
        self.creados: list[str] = []

    def csv(self, df: pd.DataFrame, nombre: str, index: bool = False) -> None:
        kw = dict(index=index, encoding="utf-8-sig")
        if self.excel_es:
            kw.update(sep=";", decimal=",")
        df_out = df.copy()
        num = df_out.select_dtypes(include="number").columns
        df_out[num] = df_out[num].round(3)
        df_out.to_csv(self.dir_csv / nombre, **kw)
        self.creados.append(str((self.dir_csv / nombre).relative_to(self.raiz)))

    def graf(self, nombre: str) -> Path:
        """Devuelve la ruta de una gráfica y la registra como creada."""
        self.creados.append(str((self.dir_graf / nombre).relative_to(self.raiz)))
        return self.dir_graf / nombre


# --------------------------------------------------------------------------- #
# Funciones compartidas: tablas y gráficas
# --------------------------------------------------------------------------- #
def tabla_bandas(
    serie_kw: pd.Series,
    p_nom: float,
    clave: pd.Series,
    grupos: list,
    fechas: pd.Series,
    dt_h: float,
) -> pd.DataFrame:
    pct = (serie_kw / p_nom) * 100
    ok = pct.notna()
    pct, clave, fechas = pct[ok], clave[ok], fechas[ok]

    banda = pd.cut(pct, BANDAS_LIMITES, labels=BANDAS_ETIQ, right=False)
    cuenta = pd.crosstab(clave, banda).reindex(columns=BANDAS_ETIQ, fill_value=0)
    total = cuenta.sum(axis=1)

    pcts = cuenta.div(total, axis=0) * 100
    pcts.columns = BANDAS_COL
    out = pcts.copy()

    horas_ref = total * dt_h / fechas.groupby(clave).nunique().reindex(total.index)
    out["horas_por_dia_consideradas"] = horas_ref

    for col_pct, col_h in zip(BANDAS_COL, BANDAS_HORAS):
        out[col_h] = (pcts[col_pct] / 100) * horas_ref

    out["pct_en_cero_(incluido_en_0_25)"] = (pct <= 0).groupby(clave).mean().reindex(
        out.index
    ) * 100
    out["intervalos_validos"] = total
    return out.reindex(grupos)


def carga_media(
    serie_kw: pd.Series, p_nom: float, clave: pd.Series, grupos: list
) -> pd.Series:
    return ((serie_kw / p_nom) * 100).groupby(clave).mean().reindex(grupos)


def grafica_bandas(
    tab_est: pd.DataFrame,
    tab_mes: pd.DataFrame,
    p_nom: float,
    referencia: str,
    ylabel: str,
    ruta: Path,
) -> None:
    """
    Histograma apilado de niveles de potencia: panel por estación (izquierda) y
    por mes (derecha), con el porcentaje dentro de cada franja, eje Y compartido
    y leyenda inferior con la potencia de referencia (100 %).

    referencia: texto que describe qué es el 100 %, p. ej. "del límite de exportación".
    """
    fig, ax = plt.subplots(
        1, 2, figsize=(14, 5), sharey=True, gridspec_kw={"width_ratios": [4, 12]}
    )
    for a, tab in zip(ax, (tab_est, tab_mes)):
        x = np.arange(len(tab))
        base = np.zeros(len(tab))
        for col, colr in zip(BANDAS_COL, BANDAS_COLORES):
            v = tab[col].to_numpy()
            a.bar(
                x,
                v,
                bottom=base,
                color=colr,
                width=0.75,
                edgecolor="white",
                linewidth=0.5,
            )
            for xi, vi, bi in zip(x, v, base):
                if vi >= 5:
                    a.text(
                        xi,
                        bi + vi / 2,
                        f"{vi:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=16,
                        color="white" if colr == BANDAS_COLORES[-1] else "black",
                    )
            base += v
        a.set_xticks(x)
        a.set_xticklabels(tab.index)
        a.set_ylim(0, 100)
        a.grid(axis="x", visible=False)

    ax[0].set_ylabel(ylabel)
    handles = [
        Patch(facecolor=col, label=lab) for col, lab in zip(BANDAS_COLORES, BANDAS_ETIQ)
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=4,
        title=f"Potencia como % {referencia} (100 % = {miles(p_nom)} kW)",
    )
    fig.tight_layout()
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)


def grafica_bandas_simple(
    tab: pd.DataFrame,
    p_nom: float,
    referencia: str,
    ylabel: str,
    ruta: Path,
) -> None:
    """
    Histograma apilado de niveles de potencia en un solo panel (estación o mes),
    con la leyenda al costado indicando qué es el 100 %.

    referencia: texto que describe qué es el 100 % (puede llevar un \\n para partirlo
    en renglones), p. ej. "de la nominal\\ndel inversor".
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    base = np.zeros(len(tab))

    for col, colr, etiq in zip(BANDAS_COL, BANDAS_COLORES, BANDAS_ETIQ):
        v = tab[col].to_numpy()
        barras = ax.bar(
            tab.index,
            v,
            bottom=base,
            color=colr,
            label=etiq,
            edgecolor="black",
            linewidth=0.5,
        )
        for barra, vi, bi in zip(barras, v, base):
            # Umbral para evitar solapamiento en segmentos muy angostos
            if vi >= 3.0:
                ax.text(
                    barra.get_x() + barra.get_width() / 2.0,
                    bi + vi / 2.0,
                    f"{vi:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=16,
                    fontweight="bold",
                    color="black" if colr in BANDAS_COLORES[:2] else "white",
                )
        base += v

    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    leg = ax.legend(
        title=f"Potencia como %\n{referencia}\n(100 % = {miles(p_nom)} kW)",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )
    # Separación entre el título de la leyenda y los indicadores de color (en puntos)
    leg._legend_box.sep = 14
    fig.tight_layout()
    fig.savefig(ruta, dpi=300, bbox_inches="tight")
    plt.close(fig)


def grafica_carga_media(df_est: pd.DataFrame, df_mes: pd.DataFrame, ruta: Path) -> None:
    """Carga media con y sin noche: panel por estación y panel por mes."""
    fig, ax = plt.subplots(
        1, 2, figsize=(14, 5), sharey=True, gridspec_kw={"width_ratios": [4, 12]}
    )

    for a, df in zip(ax, (df_est, df_mes)):
        x = np.arange(len(df))
        w = 0.38
        # Sin color explícito: se usa el ciclo de colores por defecto de matplotlib
        b1 = a.bar(
            x - w / 2,
            df["carga_media_todos_los_datos_pct"],
            w,
            label="Todos los datos (24 h)",
        )
        b2 = a.bar(
            x + w / 2,
            df["carga_media_sin_noche_pct"],
            w,
            label="Sin la noche",
        )

        for barras in (b1, b2):
            for r in barras:
                a.text(
                    r.get_x() + r.get_width() / 2,
                    r.get_height() + 0.6,
                    f"{r.get_height():.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=16,
                )
        a.set_xticks(x)
        a.set_xticklabels(df.index)
        a.grid(axis="x", visible=False)

    ax[0].set_ylabel("Carga media (%)")
    ax[0].set_ylim(
        0,
        max(
            df_est["carga_media_sin_noche_pct"].max(),
            df_mes["carga_media_sin_noche_pct"].max(),
        )
        * 1.15,
    )
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=2,
    )
    fig.tight_layout()
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)


def calcular_diurno(
    grilla: pd.DatetimeIndex, lat: float, lon: float, tz: str = ZONA_HORARIA_UY
) -> np.ndarray:
    """cos(z) en el punto medio de cada intervalo (el timestamp es el fin del intervalo)."""
    fechas_sol = (grilla - pd.Timedelta(minutes=2, seconds=30)).tz_localize(tz)
    solar_var = pvlib.solarposition.get_solarposition(fechas_sol, lat, lon)
    return np.cos(np.radians(solar_var["zenith"].to_numpy()))


# =========================================================================== #
# ANÁLISIS 1: MEDIDOR
# =========================================================================== #
def preparar_medidor(args: argparse.Namespace) -> tuple[pd.DataFrame, dict]:
    ruta = buscar_archivo(args.medidor, ARCHIVO_MEDIDOR)
    if not ruta:
        raise FileNotFoundError(f"No se encontró el archivo '{ARCHIVO_MEDIDOR}'.")

    print(f"Leyendo {ruta} ...")
    med = pd.read_csv(ruta, parse_dates=["Fecha"]).set_index("Fecha")
    med = med[~med.index.duplicated()].sort_index().iloc[:, 0].astype(float)
    paso = med.index.to_series().diff().mode().iloc[0]
    dt_h = paso / pd.Timedelta(hours=1)

    # Ajuste de período a meses completos por defecto
    if args.inicio:
        ini = pd.Timestamp(args.inicio)
    else:
        t0 = med.index.min() - paso
        ini = t0.normalize()
        if not (ini.day == 1 and t0 == ini):
            ini = ini + pd.offsets.MonthBegin(1)

    if args.fin:
        fin_excl = pd.Timestamp(args.fin) + pd.Timedelta(days=1)
    else:
        t1 = med.index.max()
        fin_excl = pd.Timestamp(t1.year, t1.month, 1)

    if fin_excl <= ini:
        sys.exit("ERROR: El período definido resulta vacío.")

    grilla = pd.date_range(ini + paso, fin_excl, freq=paso)
    p = med.reindex(grilla)
    inicio_int = grilla - paso

    cos_z = calcular_diurno(grilla, args.latitud, args.longitud)
    diurno = cos_z >= LIM_COSZ
    vacio = p.isna().to_numpy()

    vacio_noche = vacio & ~diurno
    hueco = vacio & diurno

    p_tr = p.copy()
    p_tr[vacio_noche] = 0.0  # Asignación de 0 kW a vacíos nocturnos

    d = pd.DataFrame(
        {"p_kw": p_tr.to_numpy(), "cos_z": cos_z, "diurno": diurno, "hueco": hueco},
        index=grilla,
    )
    d["fecha"] = inicio_int.normalize()
    d["mes_num"] = inicio_int.month
    d["mes"] = inicio_int.strftime("%Y-%m")
    d["estacion"] = inicio_int.month.map(ESTACION_DE_MES)

    trat = dict(
        paso=paso,
        dt_h=dt_h,
        ini=ini,
        fin_excl=fin_excl,
        archivo=ruta.name,
        vacio_noche=int(vacio_noche.sum()),
        hueco=int(hueco.sum()),
        noche_con_dato=int(((~diurno) & ~vacio).sum()),
    )
    return d, trat


def analizar_comparativa_inversores(
    df_medidor: pd.DataFrame, ruta_inversores: str | None, salida: Salida
) -> None:
    path_inv = buscar_archivo(ruta_inversores, ARCHIVO_INVERSORES)
    if not path_inv:
        print(
            "\n[Aviso] No se encontró el archivo de inversores. Se omite la"
            " comparativa."
        )
        return

    print(f"\nProcesando comparativa con inversores desde {path_inv} ...")
    df_inv = pd.read_csv(path_inv, parse_dates=["Fecha"]).set_index("Fecha")
    potencia_inversores = df_inv.select_dtypes(include="number").sum(axis=1)

    comp = (
        pd.DataFrame({"p_medidor": df_medidor["p_kw"]})
        .join(potencia_inversores.rename("p_inversores"), how="inner")
        .dropna()
    )

    if comp.empty:
        print(
            "[Aviso] No hay solapamiento de fechas entre el medidor y los"
            " inversores."
        )
        return

    res_metricas = calcular_metricas(
        medida=comp["p_medidor"], estimativo=comp["p_inversores"]
    )
    df_resumen = res_metricas.reset_index()
    df_resumen.columns = ["indicador", "valor"]
    salida.csv(df_resumen, "07_comparativa_inversores_metricas.csv")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        comp["p_inversores"], comp["p_medidor"], alpha=0.3, color="#2b5c8f", s=10
    )
    max_val = max(comp["p_inversores"].max(), comp["p_medidor"].max())
    ax.plot([0, max_val], [0, max_val], "r--", label="Identidad (1:1)")
    ax.set_xlabel("Suma Potencia Inversores (kW)")
    ax.set_ylabel("Potencia Medidor (kW)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(salida.graf("04_comparativa_inversores_medidor.png"), dpi=150)
    plt.close(fig)


def analisis_medidor(args: argparse.Namespace, salida: Salida) -> None:
    print("=== Procesando datos del medidor ===")
    d, t = preparar_medidor(args)
    p_nom = args.limite_exportacion
    dt_h = t["dt_h"]

    # Log de tratamiento de datos
    n_dias = d["fecha"].nunique()
    n_tot = len(d)
    n_dia = int(d["diurno"].sum())
    dias_anio = n_dias / 365.25
    h_lim = float((d["p_kw"] >= UMBRAL_LIMITE * p_nom).sum() * dt_h)

    filas = [
        ("Archivo", t["archivo"]),
        ("Período analizado: primer día", str(t["ini"].date())),
        (
            "Período analizado: último día",
            str((t["fin_excl"] - pd.Timedelta(days=1)).date()),
        ),
        ("Días analizados", n_dias),
        ("Resolución temporal (min)", t["paso"].total_seconds() / 60),
        ("Criterio diurno", f"cos(z) >= {LIM_COSZ}"),
        ("Potencia de referencia (100 %) (kW)", p_nom),
        ("Intervalos totales", n_tot),
        ("Intervalos diurnos", n_dia),
        ("Intervalos nocturnos", n_tot - n_dia),
        ("Horas diurnas promedio por día (h)", n_dia * dt_h / n_dias),
        ("Vacíos nocturnos tomados como 0 kW (n)", t["vacio_noche"]),
        ("Huecos diurnos excluidos del cálculo (n)", t["hueco"]),
        ("  como % de los intervalos diurnos", (t["hueco"] / n_dia) * 100),
        ("Registros con dato durante la noche (n)", t["noche_con_dato"]),
        (
            f"Horas con potencia >= {UMBRAL_LIMITE*100:.0f} % del límite (h)",
            h_lim,
        ),
        ("  promedio por año (h/año)", h_lim / dias_anio),
        ("Potencia máxima registrada (kW)", d["p_kw"].max()),
    ]
    salida.csv(
        pd.DataFrame(filas, columns=["indicador", "valor"]),
        "00_tratamiento_de_datos.csv",
    )

    huecos_mes = (
        d.groupby("mes")["hueco"].sum().rename("huecos_excluidos_n").reset_index()
    )
    huecos_mes["pct_de_intervalos_diurnos"] = (
        huecos_mes["huecos_excluidos_n"] / d[d["diurno"]].groupby("mes").size().values
    ) * 100
    salida.csv(huecos_mes, "00b_huecos_por_mes.csv")

    # Cálculo de bandas y generación de gráficos
    est_orden = [e for e in ORDEN_ESTACIONES if e in set(d["estacion"])]
    meses_orden = [m for m in range(1, 13) if m in set(d["mes_num"])]

    casos = (
        (
            "todos_los_datos",
            d["p_kw"],
            "01",
            "02",
            "% de las 24 h del día",
            "01_niveles_potencia_medidor_todos_los_datos.png",
        ),
        (
            "sin_noche",
            d["p_kw"].where(d["diurno"]),
            "03",
            "04",
            "% de las horas diurnas",
            "02_niveles_potencia_medidor_sin_noche.png",
        ),
    )

    resultados, cargas = {}, {}
    for nombre, serie, pe, pm, ylabel, png in casos:
        te = tabla_bandas(serie, p_nom, d["estacion"], est_orden, d["fecha"], dt_h)
        tm = tabla_bandas(serie, p_nom, d["mes_num"], meses_orden, d["fecha"], dt_h)
        tm.index = [MESES_ES[m - 1] for m in tm.index]

        salida.csv(
            te.rename_axis("estacion").reset_index(), f"{pe}_{nombre}_por_estacion.csv"
        )
        salida.csv(tm.rename_axis("mes").reset_index(), f"{pm}_{nombre}_por_mes.csv")
        grafica_bandas(
            te, tm, p_nom, "del límite de exportación", ylabel, salida.graf(png)
        )

        resultados[nombre] = (te, tm)
        cargas[nombre] = (
            carga_media(serie, p_nom, d["estacion"], est_orden),
            carga_media(serie, p_nom, d["mes_num"], meses_orden).rename(
                dict(zip(meses_orden, [MESES_ES[m - 1] for m in meses_orden]))
            ),
        )

    # Carga media
    tablas_carga = []
    for k, (nombre_g, pref) in enumerate((("estacion", "05"), ("mes", "06"))):
        df = pd.DataFrame(
            {
                "carga_media_todos_los_datos_pct": cargas["todos_los_datos"][k],
                "carga_media_sin_noche_pct": cargas["sin_noche"][k],
                "horas_diurnas_promedio_por_dia": resultados["sin_noche"][k][
                    "horas_por_dia_consideradas"
                ],
            }
        )
        df["potencia_media_todos_los_datos_kW"] = (
            df["carga_media_todos_los_datos_pct"] / 100
        ) * p_nom
        df["potencia_media_sin_noche_kW"] = (
            df["carga_media_sin_noche_pct"] / 100
        ) * p_nom
        tablas_carga.append(df)
        salida.csv(
            df.rename_axis(nombre_g).reset_index(),
            f"{pref}_carga_media_por_{nombre_g}.csv",
        )

    grafica_carga_media(
        tablas_carga[0],
        tablas_carga[1],
        salida.graf("03_carga_media_medidor.png"),
    )

    # Comparativa medidor vs. suma de inversores
    analizar_comparativa_inversores(d, args.inversores, salida)

    # Resumen en consola
    print("\nTratamiento de datos")
    print(pd.DataFrame(filas, columns=["indicador", "valor"]).to_string(index=False))
    for nombre, (te, _) in resultados.items():
        print(
            "\nPorcentaje del tiempo por banda de potencia, por estación"
            f" ({nombre.replace('_', ' ')})"
        )
        print(
            te[BANDAS_COL]
            .round(1)
            .rename(columns=dict(zip(BANDAS_COL, BANDAS_ETIQ)))
            .to_string()
        )

    print("\nCarga media por estación\t(% del límite de exportación)")
    print(
        tablas_carga[0][
            ["carga_media_todos_los_datos_pct", "carga_media_sin_noche_pct"]
        ]
        .round(1)
        .to_string()
    )


# =========================================================================== #
# ANÁLISIS 2: INVERSORES (2024)
# =========================================================================== #
def cargar_datos_inversores_2024(directorio: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Lee y consolida los archivos CSV de inversores del año 2024.

    Retorna:
        - df_total: DataFrame con la potencia promedio del grupo ('p_inv_prom_kw').
        - df_individuales: DataFrame con la potencia de cada inversor por separado.
    """
    archivos_2024 = sorted(list(directorio.glob(f"{EMPRESA}_Inversores_2024_*.csv")))

    if not archivos_2024:
        raise FileNotFoundError(
            f"No se encontraron archivos '{EMPRESA}_Inversores_2024_*.csv' en"
            f" '{directorio}'."
        )

    dfs_promedio = []
    dfs_indiv = []

    for archivo in archivos_2024:
        if archivo.name.startswith("~$"):
            continue
        print(f"Cargando {archivo.name}...")

        df_temp = pd.read_csv(archivo, sep=";", decimal=",")
        df_temp["Fecha"] = pd.to_datetime(
            df_temp["Fecha"], format="%d/%m/%Y %H:%M:%S", errors="coerce"
        )
        df_temp = df_temp.dropna(subset=["Fecha"]).set_index("Fecha")

        mapa_cols = {}
        for inv in INVERSORES_SELECCIONADOS:
            codigo = inv.replace("-", ".")
            col_match = [
                c
                for c in df_temp.columns
                if f"Inverter {codigo}" in c or f"inverter {codigo}" in c
            ]
            if col_match:
                mapa_cols[col_match[0]] = inv

        if mapa_cols:
            df_sub = df_temp[list(mapa_cols.keys())].rename(columns=mapa_cols)

            for col in df_sub.columns:
                df_sub[col] = pd.to_numeric(df_sub[col], errors="coerce")

            dfs_indiv.append(df_sub)

            df_prom = pd.DataFrame(index=df_sub.index)
            df_prom["p_inv_prom_kw"] = df_sub.mean(axis=1)
            dfs_promedio.append(df_prom)

    df_total = pd.concat(dfs_promedio).sort_index()
    df_total = df_total[~df_total.index.duplicated()]

    df_individuales = pd.concat(dfs_indiv).sort_index()
    df_individuales = df_individuales[~df_individuales.index.duplicated()]

    return df_total, df_individuales


def preparar_serie_inversores(
    df: pd.DataFrame, lat: float, lon: float
) -> tuple[pd.DataFrame, dict]:
    """Aplica filtrado diurno con pvlib y estructura el DataFrame para el análisis."""
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    paso = df.index.to_series().diff().mode().iloc[0]
    dt_h = paso / pd.Timedelta(hours=1)

    grilla = df.index
    p = df["p_inv_prom_kw"]

    cos_z = calcular_diurno(grilla, lat, lon)
    diurno = cos_z >= LIM_COSZ
    vacio = p.isna().to_numpy()

    vacio_noche = vacio & ~diurno
    hueco = vacio & diurno

    p_tr = p.copy()
    p_tr[vacio_noche] = 0.0

    d = pd.DataFrame(
        {"p_kw": p_tr.to_numpy(), "cos_z": cos_z, "diurno": diurno, "hueco": hueco},
        index=grilla,
    )
    inicio_int = grilla - paso
    d["fecha"] = inicio_int.normalize()
    d["mes_num"] = inicio_int.month
    d["mes"] = inicio_int.strftime("%Y-%m")
    d["estacion"] = inicio_int.month.map(ESTACION_DE_MES)

    trat = dict(
        paso=paso,
        dt_h=dt_h,
        vacio_noche=int(vacio_noche.sum()),
        hueco=int(hueco.sum()),
    )
    return d, trat


def calcular_potencia_maxima_promedio(
    df: pd.DataFrame, p_nom: float, agrupador: str, grupos: list
) -> pd.DataFrame:
    """Calcula el máximo diario de potencia activa promedio por grupo."""
    max_diario = df.groupby(["fecha", agrupador])["p_kw"].max().reset_index()

    p_max_prom_kw = max_diario.groupby(agrupador)["p_kw"].mean().reindex(grupos)
    p_max_prom_pct = (p_max_prom_kw / p_nom) * 100

    return pd.DataFrame(
        {"p_max_promedio_kW": p_max_prom_kw, "p_max_promedio_pct": p_max_prom_pct}
    )


def graficar_carga_media_inversores(df_cm: pd.DataFrame, titulo: str, ruta_out: Path):
    fig, ax1 = plt.subplots(figsize=(10, 6))

    x = np.arange(len(df_cm))
    width = 0.35

    # Sin color explícito: se usa el ciclo de colores por defecto de matplotlib
    ax1.bar(
        x - width / 2,
        df_cm["carga_media_todos_los_datos_pct"],
        width,
        label="Todos los datos",
    )
    ax1.bar(
        x + width / 2,
        df_cm["carga_media_sin_noche_pct"],
        width,
        label="Sin noche (diurno)",
    )

    ax1.set_ylabel("Factor de carga / Carga media (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_cm.index)
    ax1.set_title(titulo, fontsize=12, fontweight="bold")
    ax1.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(ruta_out, dpi=300)
    plt.close(fig)


def analisis_inversores(args: argparse.Namespace, salida: Salida) -> None:
    print("\n=== Procesando datos de Inversores 2024 ===")
    df_raw, df_indiv = cargar_datos_inversores_2024(Path(args.carpeta_inversores))

    # Potencia máxima por inversor individual
    max_por_inversor_kw = df_indiv.max()
    p_max_individual_kw = max_por_inversor_kw.max()

    df_max_indiv = pd.DataFrame(
        {
            "potencia_maxima_kw": max_por_inversor_kw,
            "potencia_maxima_pct": (max_por_inversor_kw / POTENCIA_NOMINAL_INVERSOR)
            * 100,
        }
    )
    df_max_indiv.loc["MAXIMO_ABSOLUTO"] = [
        p_max_individual_kw,
        (p_max_individual_kw / POTENCIA_NOMINAL_INVERSOR) * 100,
    ]
    salida.csv(
        df_max_indiv.rename_axis("inversor").reset_index(),
        "00_potencia_maxima_individual_inversores.csv",
    )

    print("\n--- Potencia máxima por inversor individual ---")
    print(df_max_indiv.round(2))
    print(f"\nPotencia máxima absoluta alcanzada: {p_max_individual_kw:.2f} kW\n")

    # Procesamiento temporal y estacional
    d, trat = preparar_serie_inversores(df_raw, args.latitud, args.longitud)

    p_nom = POTENCIA_NOMINAL_INVERSOR
    dt_h = trat["dt_h"]

    est_orden = [e for e in ORDEN_ESTACIONES if e in set(d["estacion"])]
    meses_orden = [m for m in range(1, 13) if m in set(d["mes_num"])]

    casos = (
        ("todos_los_datos", d["p_kw"], "08", "09", "% de las 24 h del día"),
        (
            "sin_noche",
            d["p_kw"].where(d["diurno"]),
            "10",
            "11",
            "% de las horas diurnas",
        ),
    )

    resultados, cargas = {}, {}
    for nombre, serie, pe, pm, ylabel in casos:
        te = tabla_bandas(serie, p_nom, d["estacion"], est_orden, d["fecha"], dt_h)
        tm = tabla_bandas(serie, p_nom, d["mes_num"], meses_orden, d["fecha"], dt_h)
        tm.index = [MESES_ES[m - 1] for m in tm.index]

        salida.csv(
            te.rename_axis("estacion").reset_index(),
            f"{pe}_{nombre}_inversores_por_estacion.csv",
        )
        salida.csv(
            tm.rename_axis("mes").reset_index(),
            f"{pm}_{nombre}_inversores_por_mes.csv",
        )

        # Una figura por estación y otra por mes, con la referencia del 100 %
        for tab, pref_g, sufijo in ((te, pe, "estacion"), (tm, pm, "mes")):
            grafica_bandas_simple(
                tab,
                p_nom,
                "de la nominal\ndel inversor",
                ylabel,
                salida.graf(f"{pref_g}_{nombre}_inversores_{sufijo}.png"),
            )

        resultados[nombre] = (te, tm)
        cargas[nombre] = (
            carga_media(serie, p_nom, d["estacion"], est_orden),
            carga_media(serie, p_nom, d["mes_num"], meses_orden).rename(
                dict(zip(meses_orden, [MESES_ES[m - 1] for m in meses_orden]))
            ),
        )

    # Carga media y potencia máxima promedio
    for k, (nombre_g, pref) in enumerate((("estacion", "12"), ("mes", "13"))):
        grupos = (
            est_orden
            if nombre_g == "estacion"
            else [MESES_ES[m - 1] for m in meses_orden]
        )

        df_pmax = calcular_potencia_maxima_promedio(d, p_nom, nombre_g, grupos)

        df_cm = pd.DataFrame(
            {
                "carga_media_todos_los_datos_pct": cargas["todos_los_datos"][k],
                "carga_media_sin_noche_pct": cargas["sin_noche"][k],
                "horas_diurnas_promedio_por_dia": resultados["sin_noche"][k][
                    "horas_por_dia_consideradas"
                ],
            }
        )
        df_cm["potencia_media_todos_los_datos_kW"] = (
            df_cm["carga_media_todos_los_datos_pct"] / 100
        ) * p_nom
        df_cm["potencia_media_sin_noche_kW"] = (
            df_cm["carga_media_sin_noche_pct"] / 100
        ) * p_nom
        df_cm["potencia_maxima_promedio_kW"] = df_pmax["p_max_promedio_kW"]
        df_cm["potencia_maxima_promedio_pct"] = df_pmax["p_max_promedio_pct"]

        salida.csv(
            df_cm.rename_axis(nombre_g).reset_index(),
            f"{pref}_carga_media_inversores_por_{nombre_g}.csv",
        )
        graficar_carga_media_inversores(
            df_cm,
            f"Carga Media de Inversores por {nombre_g.capitalize()} (2024)",
            salida.graf(f"{pref}_carga_media_inversores_por_{nombre_g}.png"),
        )

    print("\n[OK] Análisis de inversores 2024 finalizado exitosamente.")


# --------------------------------------------------------------------------- #
# Ejecución principal
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(
        description="Análisis estacional y mensual de la planta.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--analisis",
        choices=["ambos", "medidor", "inversores"],
        default="ambos",
        help="qué análisis ejecutar",
    )
    ap.add_argument("--medidor", help="CSV de potencia activa exportada")
    ap.add_argument(
        "--inversores",
        help="CSV de potencia de inversores (comparativa con el medidor)",
    )
    ap.add_argument(
        "--carpeta-inversores",
        default=str(CARPETA_INVERSORES_2024),
        help="carpeta con los <empresa>_Inversores_2024_*.csv",
    )
    ap.add_argument(
        "--salida",
        default=None,
        help="Carpeta de salida (por defecto resultados/ e imagenes/planta_real/analisis_medidor)",
    )
    ap.add_argument(
        "--limite-exportacion",
        type=float,
        default=10000.0,
        help="Límite de exportación (kW)",
    )
    ap.add_argument("--latitud", type=float, default=LATITUD_PLANTA)
    ap.add_argument("--longitud", type=float, default=LONGITUD_PLANTA)
    ap.add_argument("--inicio", metavar="AAAA-MM-DD", help="Fecha inicial (medidor)")
    ap.add_argument("--fin", metavar="AAAA-MM-DD", help="Fecha final (medidor)")
    ap.add_argument(
        "--excel-es", action="store_true", help="Formato CSV para Excel en español"
    )
    args = ap.parse_args()

    salida = Salida(args.salida, args.excel_es)
    pasos = []
    if args.analisis in ("ambos", "medidor"):
        pasos.append(("medidor", analisis_medidor))
    if args.analisis in ("ambos", "inversores"):
        pasos.append(("inversores", analisis_inversores))

    for nombre, fn in pasos:
        try:
            fn(args, salida)
        except FileNotFoundError as e:
            # Si se pidió solo este análisis, es un error; si no, se sigue con el otro
            if args.analisis == nombre:
                sys.exit(f"ERROR: {e}")
            print(f"\n[Aviso] Se omite el análisis de {nombre}: {e}")

    print(
        f"\nProceso finalizado. Se generaron {len(salida.creados)} archivos en:\n"
        f" {salida.raiz}"
    )


if __name__ == "__main__":
    main()
