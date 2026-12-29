#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analisis_planta.py
==================
Analiza los datos de SCADA de una planta fotovoltaica (potencia por inversor y
potencia activa exportada en el medidor) y guarda tablas (CSV) y gráficas (PNG)
en resultados/planta_real/analisis_potencia (tablas) e
imagenes/planta_real/analisis_potencia (gráficas).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import argparse
import datetime
import math
import re
import traceback
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # no requiere pantalla
import matplotlib.cm as cm
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------- #
# Parámetros del análisis (ajustables)
# --------------------------------------------------------------------------- #
DIR_CSV_DEFECTO = rutas.RESULTADOS / "planta_real" / "analisis_potencia"
DIR_GRAF_DEFECTO = rutas.IMAGENES / "planta_real" / "analisis_potencia"
CARPETA_DATOS = rutas.DATOS_PROCESADOS  # carpeta donde están los CSV de entrada
UMBRAL_LIMITE = 0.99  # "en el límite" si P >= 99 % del límite de exportación
MIN_HORAS_RECORTE = 0.25  # horas mínimas en el límite para contar un día con recorte
UMBRAL_PRODUCCION = (
    0.05  # fracción de la potencia nominal para considerar "produciendo"
)
UMBRAL_MEDIDOR_CERO = (
    0.01  # vacío del medidor con inversores < 1 % de la nominal => se toma como 0 kW
)
UMBRAL_INV_PRODUCTIVO = (
    0.10  # mediana de inversores > 10 % de su nominal => flota produciendo
)
UMBRAL_INV_CERO_KW = (
    1.0  # un inversor con < 1 kW en horario productivo se considera "caído"
)
INDICE_RAMPA_DIA_LIMPIO = (
    3.0  # índice de rampa máx. para mostrar un día de recorte "limpio" (sin nubes)
)
COBERTURA_MIN_DIA = 0.98  # cobertura mínima de datos para elegir días representativos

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
ORDEN_ESTACIONES = ["Verano", "Otoño", "Invierno", "Primavera"]
ESTACIONES = {
    "sur": {
        12: "Verano",
        1: "Verano",
        2: "Verano",
        3: "Otoño",
        4: "Otoño",
        5: "Otoño",
        6: "Invierno",
        7: "Invierno",
        8: "Invierno",
        9: "Primavera",
        10: "Primavera",
        11: "Primavera",
    },
    "norte": {
        12: "Invierno",
        1: "Invierno",
        2: "Invierno",
        3: "Primavera",
        4: "Primavera",
        5: "Primavera",
        6: "Verano",
        7: "Verano",
        8: "Verano",
        9: "Otoño",
        10: "Otoño",
        11: "Otoño",
    },
}
COLOR_BLOQUE = {1: "#1f77b4", 2: "#ff7f0e"}
# Bandas de potencia para la sección 10 (en % de la potencia nominal de referencia)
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
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 16,
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "legend.frameon": False,
    }
)


# --------------------------------------------------------------------------- #
# Función para inspección visual / mapa de calor
# --------------------------------------------------------------------------- #
def graficar_datos_estacion(I, Tiempo, PX, EST, UTC, titulo, MAX):
    """
    Grafica el mapa de calor de datos temporales sin realizar promedios.
    """
    strUTC = str(UTC)
    if UTC > 0:
        strUTC = "+" + strUTC

    dat_dia = int(24 * 60 / PX)

    iniTIME = datetime.datetime(
        Tiempo.year.iloc[0], Tiempo.month.iloc[0], Tiempo.day.iloc[0], 0, 0
    )
    finTIME = datetime.datetime(
        Tiempo.year.iloc[-1], Tiempo.month.iloc[-1], Tiempo.day.iloc[-1], 23, 59
    )
    Tdiario = pd.date_range(iniTIME, finTIME, freq="D")
    Tfino = pd.date_range(iniTIME, finTIME, freq=str(PX) + "min")

    Icompleto = pd.Series(index=Tfino, dtype=float)
    Icompleto = Icompleto.combine_first(I)

    Imat = Icompleto.values.reshape(len(Tdiario), dat_dia)
    Imat = np.transpose(Imat)

    cambio_de_anho = np.where((Tdiario.year[1:] - Tdiario.year[:-1]) == 1)
    index = cambio_de_anho[0]
    index = np.append(0, index) + 1

    plt.rcParams["font.size"] = 16
    plt.rcParams["axes.labelsize"] = "large"
    plt.rcParams["xtick.labelsize"] = 16
    plt.rcParams["ytick.labelsize"] = 16
    plt.rcParams["axes.spines.bottom"] = True
    plt.rcParams["axes.spines.left"] = True
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["figure.facecolor"] = "white"

    fig = plt.figure(figsize=(40, 5))
    heatmap = plt.imshow(
        Imat, origin="lower", aspect="auto", cmap=cm.magma, vmin=0, vmax=MAX
    )
    cbar = plt.colorbar(heatmap)
    cbar.set_label(titulo)
    plt.title("estación : " + EST)
    plt.ylabel("Hora estándar " + strUTC)
    plt.yticks(np.arange(0, 24 * 60 / PX, 3 * 60 / PX), np.arange(0, 24, 3))
    plt.xticks(index, Tdiario[index].year)
    plt.ylim([3 * 60 / PX, 23 * 60 / PX])
    plt.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Contexto compartido entre pasos
# --------------------------------------------------------------------------- #
@dataclass
class Ctx:
    d: pd.DataFrame
    inv: pd.DataFrame
    n_inv: int
    paso: pd.Timedelta
    dt_h: float
    paso_min: float
    p_inv_nom: float
    p_limite: float
    p_nom_planta: float
    umbral_limite: float
    etiquetas_ano: dict
    dir_salida: Path
    dir_csv: Path
    dir_graf: Path
    args: argparse.Namespace
    res: dict = field(default_factory=dict)
    archivos: list = field(default_factory=list)


def guardar_csv(c: Ctx, df: pd.DataFrame, nombre: str, index: bool = False) -> None:
    ruta = c.dir_csv / nombre
    kw = dict(index=index, encoding="utf-8-sig")
    if c.args.excel_es:
        kw.update(sep=";", decimal=",")
    num = df.select_dtypes(include="number").columns
    df = df.copy()
    df[num] = df[num].round(3)
    df.to_csv(ruta, **kw)
    c.archivos.append(str(ruta.relative_to(c.dir_salida)))


def guardar_fig(c: Ctx, fig, nombre: str) -> None:
    ruta = c.dir_graf / nombre
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)
    c.archivos.append(str(ruta.relative_to(c.dir_salida)))


def fmt_hora_eje(ax, eje="x", paso=2):
    a = ax.xaxis if eje == "x" else ax.yaxis
    a.set_major_locator(MultipleLocator(paso))
    a.set_major_formatter(FuncFormatter(lambda v, pos: f"{int(round(v)):02d}:00"))


def fmt_fecha_eje(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))

    def _f(x, pos=None):
        dt = mdates.num2date(x)
        return f"{MESES_ES[dt.month - 1]}\n{dt.year}"

    ax.xaxis.set_major_formatter(FuncFormatter(_f))


def miles(x) -> str:
    return f"{x:,.0f}".replace(",", ".")


# --------------------------------------------------------------------------- #
# Carga y preparación
# --------------------------------------------------------------------------- #
def buscar_archivo(explicito, carpeta: Path, nombre_defecto: str) -> Path:
    p = Path(explicito).expanduser() if explicito else Path(carpeta) / nombre_defecto
    if not p.exists():
        sys.exit(
            f"ERROR: no existe el archivo {p}. "
            "Indicá la ruta con --medidor / --inversores."
        )
    return p


def preparar(args) -> Ctx:
    ruta_med = buscar_archivo(
        args.medidor, CARPETA_DATOS, "potencia_activa_exportada.csv"
    )
    ruta_inv = buscar_archivo(args.inversores, CARPETA_DATOS, "potencia_inversores.csv")
    print(f"Leyendo {ruta_med.name} y {ruta_inv.name} ...")

    med = pd.read_csv(ruta_med, parse_dates=["Fecha"]).set_index("Fecha")
    med = (
        med[~med.index.duplicated()]
        .sort_index()
        .iloc[:, 0]
        .astype(float)
        .rename("medidor_raw")
    )

    inv = pd.read_csv(ruta_inv, parse_dates=["Fecha"]).set_index("Fecha")
    inv = inv[~inv.index.duplicated()].sort_index().astype(float)
    nuevos = {}
    for col in inv.columns:
        m = re.search(r"(\d+)\.(\d+)", col)
        nuevos[col] = f"{int(m.group(1))}.{int(m.group(2)):02d}" if m else col
    inv = inv.rename(columns=nuevos)
    inv = inv[sorted(inv.columns)]
    n_inv = inv.shape[1]

    paso = inv.index.to_series().diff().mode().iloc[0]
    dt_h = paso / pd.Timedelta(hours=1)

    ini = max(med.index.min(), inv.index.min())
    fin = min(med.index.max(), inv.index.max())
    inv = inv.loc[ini:fin]
    med = med.reindex(inv.index)

    d = pd.DataFrame(index=inv.index)
    d["n_rep"] = inv.notna().sum(axis=1)
    d["p_planta"] = inv.mean(axis=1) * n_inv
    d["p_suma_completa"] = inv.sum(axis=1).where(d["n_rep"] == n_inv)
    d["medidor_raw"] = med
    casi_cero = d["p_planta"] < UMBRAL_MEDIDOR_CERO * n_inv * args.potencia_inversor
    d["medidor"] = d["medidor_raw"].mask(d["medidor_raw"].isna() & casi_cero, 0.0)
    d["p_exp"] = d["medidor"].fillna(d["p_planta"])
    d["e_gen_kwh"] = d["p_planta"] * dt_h
    d["e_exp_kwh"] = d["medidor"] * dt_h

    t0 = d.index - paso
    d["fecha"] = t0.normalize()
    d["hora"] = t0.hour + t0.minute / 60
    d["hora_h"] = t0.hour
    d["mes"] = t0.strftime("%Y-%m")

    h_prod = d["hora"].where(d["p_planta"] > 0)
    h_ini = h_prod.groupby(d["fecha"]).transform("min")
    h_fin = h_prod.groupby(d["fecha"]).transform("max")
    d["diurno"] = (d["hora"] >= h_ini) & (d["hora"] <= h_fin)
    d["estacion"] = t0.month.map(ESTACIONES[args.hemisferio])
    mes_abs = t0.year * 12 + t0.month - 1
    d["ano_op"] = (mes_abs - mes_abs.min()) // 12 + 1

    etiquetas = {}
    for k, sub in d.groupby("ano_op"):
        m_ini, m_fin = sub["mes"].min(), sub["mes"].max()
        parcial = " parcial" if sub["mes"].nunique() < 12 else ""
        etiquetas[int(k)] = f"Año {int(k)}{parcial} ({m_ini} a {m_fin})"

    if args.salida:  # carpeta de salida explícita: csv/ y graficas/ adentro
        dir_salida = Path(args.salida).expanduser().resolve()
        dir_csv, dir_graf = dir_salida / "csv", dir_salida / "graficas"
    else:
        dir_salida = rutas.RAIZ
        dir_csv, dir_graf = DIR_CSV_DEFECTO, DIR_GRAF_DEFECTO
    dir_csv.mkdir(parents=True, exist_ok=True)
    dir_graf.mkdir(parents=True, exist_ok=True)

    print(
        f"  {n_inv} inversores | paso {paso.total_seconds()/60:.0f} min | "
        f"{d.index.min() - paso} -> {d.index.max()} | {len(d):,} intervalos"
    )

    return Ctx(
        d=d,
        inv=inv,
        n_inv=n_inv,
        paso=paso,
        dt_h=dt_h,
        paso_min=paso.total_seconds() / 60,
        p_inv_nom=args.potencia_inversor,
        p_limite=args.limite_exportacion,
        p_nom_planta=n_inv * args.potencia_inversor,
        umbral_limite=UMBRAL_LIMITE,
        etiquetas_ano=etiquetas,
        dir_salida=dir_salida,
        dir_csv=dir_csv,
        dir_graf=dir_graf,
        args=args,
    )


# --------------------------------------------------------------------------- #
# 01. Calidad de datos
# --------------------------------------------------------------------------- #
def paso_calidad(c: Ctx):
    d, inv, N = c.d, c.inv, c.n_inv
    incompletos = d["n_rep"] < N
    parciales = (d["n_rep"] > 0) & incompletos
    filas = [
        ("Inicio del período analizado", str(d.index.min() - c.paso)),
        ("Fin del período analizado", str(d.index.max())),
        ("Resolución temporal [min]", c.paso_min),
        ("Cantidad de inversores", N),
        ("Potencia nominal total de inversores [kW]", c.p_nom_planta),
        ("Límite de exportación considerado [kW]", c.p_limite),
        ("Intervalos totales", len(d)),
        (
            "Intervalos con algún inversor sin dato [%]",
            round(incompletos.mean() * 100, 3),
        ),
        (
            "  de ellos, con reporte parcial (algunos inversores) [%]",
            round(parciales.mean() * 100, 3),
        ),
        (
            "  de ellos, sin ningún inversor reportando [%]",
            round((d["n_rep"] == 0).mean() * 100, 3),
        ),
        (
            "Medidor: vacíos totales en el archivo [%]",
            round(d["medidor_raw"].isna().mean() * 100, 2),
        ),
        (
            "Medidor: vacíos con inversores < 1 % de la nominal (noche, amanecer, atardecer) tomados como 0 kW [n]",
            int((d["medidor_raw"].isna() & d["medidor"].notna()).sum()),
        ),
        (
            "Medidor: vacíos con la planta produciendo (>= 1 % de la nominal), sin rellenar [n]",
            int(d["medidor"].isna().sum()),
        ),
        ("Medidor: potencia máxima [kW]", round(d["medidor_raw"].max(), 2)),
        ("Inversores: potencia máxima individual [kW]", round(inv.max().max(), 2)),
        (
            "Inversores: potencia máxima de la planta (suma) [kW]",
            round(d["p_suma_completa"].max(), 2),
        ),
    ]
    guardar_csv(
        c, pd.DataFrame(filas, columns=["indicador", "valor"]), "01_calidad_datos.csv"
    )

    fm = pd.DataFrame(
        {
            "intervalos": d.groupby("mes").size(),
            "pct_intervalos_con_inversores_sin_dato": incompletos.groupby(
                d["mes"]
            ).mean()
            * 100,
            "medidor_vacios_en_horario_produccion": d["medidor"]
            .isna()
            .groupby(d["mes"])
            .sum(),
        }
    ).reset_index()
    guardar_csv(c, fm, "01b_faltantes_por_mes.csv")

    fi = pd.DataFrame(
        {"inversor": inv.columns, "pct_sin_dato": (inv.isna().mean() * 100).values}
    )
    guardar_csv(c, fi, "01c_faltantes_por_inversor.csv")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharex=True)
    ax[0].bar(fm["mes"], fm["pct_intervalos_con_inversores_sin_dato"], color="#d62728")
    ax[0].set_ylabel("Intervalos con inversores\nsin dato [% del mes]")
    ax[1].bar(fm["mes"], fm["medidor_vacios_en_horario_produccion"], color="#7f7f7f")
    ax[1].set_ylabel("Intervalos del medidor vacíos\ncon la planta produciendo")
    for a in ax:
        a.tick_params(axis="x", rotation=90)
    guardar_fig(c, fig, "01_faltantes_por_mes.png")


# --------------------------------------------------------------------------- #
# 05 (base). Tabla diaria
# --------------------------------------------------------------------------- #
def paso_diario(c: Ctx):
    d, N = c.d, c.n_inv
    g = d.groupby("fecha")
    umb = c.umbral_limite * c.p_limite
    dp_abs = d["p_planta"].diff().abs()
    pico = g["p_planta"].max()
    diario = pd.DataFrame(
        {
            "energia_generada_MWh": g["e_gen_kwh"].sum() / 1000,
            "energia_exportada_MWh": g["e_exp_kwh"].sum() / 1000,
            "pico_planta_kW": pico,
            "pico_medidor_kW": g["medidor"].max(),
            "horas_con_produccion": (d["p_planta"] > 0).groupby(d["fecha"]).sum()
            * c.dt_h,
            "horas_en_limite": (d["p_exp"] >= umb).groupby(d["fecha"]).sum() * c.dt_h,
            "indice_rampa": dp_abs.groupby(d["fecha"]).sum() / pico,
            "cobertura_inversores": (d["n_rep"] == N).groupby(d["fecha"]).mean(),
            "estacion": g["estacion"].first(),
            "mes": g["mes"].first(),
            "ano_op": g["ano_op"].first(),
        }
    )
    diario["indice_rampa"] = diario["indice_rampa"].replace([np.inf, -np.inf], np.nan)
    diario = diario.reset_index()
    c.res["diario"] = diario
    guardar_csv(c, diario, "05_energia_diaria.csv")


# --------------------------------------------------------------------------- #
# 02. Día despejado vs. nublado
# --------------------------------------------------------------------------- #
def paso_dias_tipicos(c: Ctx):
    d, diario = c.d, c.res["diario"]
    lim_mw = c.p_limite / 1000
    elegidos = []
    if c.args.dias_comparar:
        for f in c.args.dias_comparar:
            elegidos.append(("Personalizado", "Día elegido", pd.Timestamp(f)))
    else:
        cand = diario[diario["cobertura_inversores"] >= COBERTURA_MIN_DIA]
        for est in ORDEN_ESTACIONES:
            ce = cand[cand["estacion"] == est]
            if len(ce) < 10:
                continue
            e = ce["energia_generada_MWh"]
            h_ref = ce["horas_con_produccion"].quantile(0.90)
            completos = ce["horas_con_produccion"] >= 0.95 * h_ref
            desp = ce.loc[(e >= e.quantile(0.80)) & completos, "indice_rampa"].idxmin()
            nubl = ce.loc[e >= e.quantile(0.30), "indice_rampa"].idxmax()
            elegidos.append((est, "Despejado", ce.loc[desp, "fecha"]))
            elegidos.append((est, "Nublado (muy variable)", ce.loc[nubl, "fecha"]))

    filas, curvas = [], {}
    for est, tipo, f in elegidos:
        sub = d[d["fecha"] == f]
        if sub.empty:
            print(f"  AVISO: no hay datos para {f.date()}")
            continue
        e_mwh = sub["e_gen_kwh"].sum() / 1000
        curvas[(est, tipo, f)] = (sub, e_mwh)
        filas.append(
            pd.DataFrame(
                {
                    "estacion": est,
                    "tipo": tipo,
                    "fecha": f.date(),
                    "hora": sub["hora"].values,
                    "p_planta_kW": sub["p_planta"].values,
                    "p_exportada_kW": sub["medidor"].values,
                }
            )
        )
    if not filas:
        return
    guardar_csv(c, pd.concat(filas), "02_dias_representativos.csv")

    estaciones = list(dict.fromkeys(k[0] for k in curvas))
    if estaciones == ["Personalizado"]:
        fig, axs = plt.subplots(1, 1, figsize=(9, 5))
        axs = {"Personalizado": axs}
    else:
        fig, arr = plt.subplots(2, 2, figsize=(13, 8), sharey=True)
        axs = dict(zip(estaciones, arr.ravel()))
    colores = {"Despejado": "#e69f00", "Nublado (muy variable)": "#56789c"}
    for (est, tipo, f), (sub, e_mwh) in curvas.items():
        ax = axs[est]
        ax.plot(
            sub["hora"],
            sub["p_planta"] / 1000,
            color=colores.get(tipo),
            lw=1.6,
            label=f"{tipo}: {f.date()} ({e_mwh:.1f} MWh)",
        )
    for est, ax in axs.items():
        ax.axhline(lim_mw, color="red", ls=":", lw=1)
        ax.text(4.1, lim_mw + 0.1, "límite de exportación", color="red", fontsize=8)
        ax.set_xlim(4, 21)
        fmt_hora_eje(ax)
        if est != "Personalizado":
            ax.set_title(est)
        ax.set_xlabel("Hora del día")
        ax.set_ylabel("Potencia de la planta [MW]")
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    guardar_fig(c, fig, "02_dia_despejado_vs_nublado.png")


# --------------------------------------------------------------------------- #
# 03. Perfil típico por estación
# --------------------------------------------------------------------------- #
def paso_perfil_estacional(c: Ctx):
    d = c.d
    g = d.groupby(["estacion", "hora"])["p_planta"]
    perfil = pd.concat(
        [
            g.mean().rename("media_kW"),
            g.median().rename("mediana_kW"),
            g.quantile(0.10).rename("p10_kW"),
            g.quantile(0.90).rename("p90_kW"),
        ],
        axis=1,
    ).reset_index()
    guardar_csv(c, perfil, "03_perfil_tipico_por_estacion.csv")

    fig, arr = plt.subplots(2, 2, figsize=(13, 8), sharey=True, sharex=True)
    for est, ax in zip(ORDEN_ESTACIONES, arr.ravel()):
        p = perfil[perfil["estacion"] == est]
        if p.empty:
            ax.set_visible(False)
            continue
        ax.fill_between(
            p["hora"],
            p["p10_kW"] / 1000,
            p["p90_kW"] / 1000,
            alpha=0.25,
            label="Variabilidad",
        )
        ax.plot(p["hora"], p["media_kW"] / 1000, lw=2, label="Promedio")
        ax.axhline(c.p_limite / 1000, color="red", ls=":", lw=1)
        ax.set_title(est)
        ax.set_xlim(4, 21)
        fmt_hora_eje(ax)
        ax.set_xlabel("Hora del día")
        ax.set_ylabel("Potencia de la planta [MW]")
        ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    guardar_fig(c, fig, "03_perfil_tipico_por_estacion.png")


# --------------------------------------------------------------------------- #
# 04. Mapas de calor
# --------------------------------------------------------------------------- #
def paso_mapas_calor(c: Ctx):
    d = c.d
    tiempo = d.index.to_series()

    # 1. Mapa de calor para la suma de inversores
    fig_inv = graficar_datos_estacion(
        I=d["p_planta"],
        Tiempo=tiempo,
        PX=c.paso_min,
        EST="Suma Inversores",
        UTC=-3,
        titulo=r"Potencia Inversores [$kW$]",
        MAX=c.p_nom_planta,
    )
    guardar_fig(c, fig_inv, "04a_mapa_calor_hora_fecha.png")

    # 2. Mapa de calor para la potencia exportada del medidor
    fig_med = graficar_datos_estacion(
        I=d["medidor"],
        Tiempo=tiempo,
        PX=c.paso_min,
        EST="Medidor Exportada",
        UTC=-3,
        titulo=r"Potencia Exportada [$kW$]",
        MAX=c.p_limite,
    )
    guardar_fig(c, fig_med, "04a_mapa_calor_hora_fecha_medidor.png")

    # hora x mes
    hm = d.groupby(["hora_h", "mes"])["p_planta"].mean().unstack("mes")
    guardar_csv(c, hm, "04_potencia_media_hora_mes.csv", index=True)
    fig, ax = plt.subplots(figsize=(13, 5))
    im = ax.imshow(hm.loc[4:21].values / 1000, aspect="auto", cmap="magma", vmin=0)
    ax.set_xticks(range(len(hm.columns)))
    ax.set_xticklabels(hm.columns, rotation=90)
    ax.set_yticks(range(18))
    ax.set_yticklabels(range(4, 22))
    ax.grid(False)
    ax.set_ylabel("Hora del día")
    fig.colorbar(im, ax=ax, label="Potencia media [MW]", pad=0.01)
    guardar_fig(c, fig, "04b_mapa_calor_hora_mes.png")


# --------------------------------------------------------------------------- #
# 05. Energía mensual y diaria
# --------------------------------------------------------------------------- #
def paso_energia(c: Ctx):
    diario = c.res["diario"]
    m = (
        diario.groupby("mes")
        .agg(
            ano_op=("ano_op", "first"),
            dias=("fecha", "count"),
            energia_generada_MWh=("energia_generada_MWh", "sum"),
            energia_exportada_MWh=("energia_exportada_MWh", "sum"),
            pico_planta_kW=("pico_planta_kW", "max"),
        )
        .reset_index()
    )
    m["energia_media_diaria_MWh"] = m["energia_generada_MWh"] / m["dias"]
    m["factor_capacidad_pct"] = (
        m["energia_generada_MWh"] * 1000 / (c.p_nom_planta * m["dias"] * 24) * 100
    )
    m["horas_equivalentes_kWh_por_kW"] = (
        m["energia_generada_MWh"] * 1000 / c.p_nom_planta
    )
    guardar_csv(c, m, "05b_energia_mensual.csv")

    m["pos"] = m.groupby("ano_op").cumcount()
    m["mes_num"] = m["mes"].str[5:7].astype(int)
    anos = sorted(m["ano_op"].unique())
    ancho = 0.8 / len(anos)
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, k in enumerate(anos):
        s = m[m["ano_op"] == k]
        ax.bar(
            s["pos"] + (i - (len(anos) - 1) / 2) * ancho,
            s["energia_generada_MWh"] / 1000,
            ancho,
            label=c.etiquetas_ano[int(k)],
        )
    etq = m.groupby("pos")["mes_num"].first().map(lambda x: MESES_ES[x - 1])
    ax.set_xticks(etq.index)
    ax.set_xticklabels(etq.values)
    ax.set_ylabel("Energía generada [GWh]")
    ax.legend()
    guardar_fig(c, fig, "05a_energia_mensual_interanual.png")

    fig, ax = plt.subplots(figsize=(14, 4.5))
    s = diario.set_index("fecha")["energia_generada_MWh"]
    ax.plot(s.index, s.values, lw=0.7, color="#9ecae1", label="Diaria")
    ax.plot(
        s.index,
        s.rolling(7, center=True, min_periods=4).mean(),
        lw=2,
        color="#08519c",
        label="Media móvil 7 días",
    )
    mala = diario[diario["cobertura_inversores"] < 0.90]
    if len(mala):
        ax.scatter(
            mala["fecha"],
            mala["energia_generada_MWh"],
            color="red",
            s=14,
            zorder=3,
            label="Día con < 90 % de datos completos",
        )
    fmt_fecha_eje(ax)
    ax.set_ylabel("Energía generada [MWh/día]")
    ax.legend(ncol=3)
    guardar_fig(c, fig, "05b_energia_diaria.png")


# --------------------------------------------------------------------------- #
# 06. Recorte por límite de exportación
# --------------------------------------------------------------------------- #
def _recorte_de_dia(c: Ctx, sub: pd.DataFrame):
    umb = c.umbral_limite * c.p_limite
    p = sub["p_exp"].to_numpy(float)
    p0 = np.nan_to_num(p)
    en_lim = p0 >= umb
    perdida_max = float(
        np.sum(np.where(en_lim, np.maximum(c.p_nom_planta - p0, 0), 0.0))
        * c.dt_h
        / 1000
    )
    return dict(
        hora=sub["hora"].to_numpy(float),
        p=p,
        en_lim=en_lim,
        perdida_max_MWh=perdida_max,
    )


def paso_recorte(c: Ctx):
    d, diario = c.d, c.res["diario"]
    umb = c.umbral_limite * c.p_limite
    idx = d.groupby("fecha").indices
    cand = diario[diario["horas_en_limite"] >= MIN_HORAS_RECORTE]

    filas = []
    for _, r in cand.iterrows():
        rc = _recorte_de_dia(c, d.iloc[idx[r["fecha"]]])
        filas.append(
            dict(
                fecha=r["fecha"].date(),
                mes=r["mes"],
                ano_op=r["ano_op"],
                estacion=r["estacion"],
                horas_en_limite=r["horas_en_limite"],
                energia_generada_MWh=r["energia_generada_MWh"],
                indice_rampa=r["indice_rampa"],
                cobertura_inversores=r["cobertura_inversores"],
                energia_recortada_max_MWh=rc["perdida_max_MWh"],
            )
        )
    cols = [
        "fecha",
        "mes",
        "ano_op",
        "estacion",
        "horas_en_limite",
        "energia_generada_MWh",
        "indice_rampa",
        "cobertura_inversores",
        "energia_recortada_max_MWh",
    ]
    rd = pd.DataFrame(filas, columns=cols)
    c.res["recorte_dia"] = rd
    guardar_csv(c, rd, "06_recorte_por_dia.csv")

    meses = sorted(d["mes"].unique())
    mens = pd.DataFrame(index=pd.Index(meses, name="mes"))
    if len(rd):
        g = rd.groupby("mes")
        mens["dias_con_recorte"] = g.size()
        mens["horas_en_limite"] = g["horas_en_limite"].sum()
        mens["energia_recortada_max_MWh"] = g["energia_recortada_max_MWh"].sum()
    else:
        for col in ("dias_con_recorte", "horas_en_limite", "energia_recortada_max_MWh"):
            mens[col] = 0.0
    mens = mens.fillna(0)
    mens["energia_exportada_MWh"] = diario.groupby("mes")["energia_exportada_MWh"].sum()
    mens["pct_recorte_cota_superior"] = (
        mens["energia_recortada_max_MWh"]
        / (mens["energia_exportada_MWh"] + mens["energia_recortada_max_MWh"])
        * 100
    )
    mens = mens.reset_index()
    c.res["recorte_mes"] = mens
    guardar_csv(c, mens, "06b_recorte_por_mes.csv")

    fecha = None
    if c.args.dia_recorte:
        fecha = pd.Timestamp(c.args.dia_recorte)
    elif len(rd):
        limpios = rd[
            (rd["indice_rampa"] <= INDICE_RAMPA_DIA_LIMPIO)
            & (rd["cobertura_inversores"] >= COBERTURA_MIN_DIA)
        ]
        base = limpios if len(limpios) else rd
        fecha = pd.Timestamp(base.loc[base["horas_en_limite"].idxmax(), "fecha"])
    if fecha is not None and fecha in idx:
        rc = _recorte_de_dia(c, d.iloc[idx[fecha]])
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.plot(
            rc["hora"],
            rc["p"] / 1000,
            color="#1f77b4",
            lw=2,
            label=f"Potencia exportada real ({fecha:%Y-%m-%d})",
        )
        ax.fill_between(
            rc["hora"],
            rc["p"] / 1000,
            c.p_nom_planta / 1000,
            where=rc["en_lim"],
            color="#ff7f0e",
            alpha=0.45,
            label=f"Margen recortable (cota superior): {rc['perdida_max_MWh']:.1f} MWh",
        )
        ax.axhline(
            c.p_limite / 1000,
            color="red",
            ls=":",
            label=f"Límite de exportación ({c.p_limite/1000:.1f} MW)",
        )
        ax.axhline(
            c.p_nom_planta / 1000,
            color="gray",
            ls=":",
            label=f"Capacidad AC de inversores ({c.p_nom_planta/1000:.2f} MW)",
        )
        ax.set_xlim(4, 21)
        fmt_hora_eje(ax)
        ax.set_ylim(0, c.p_nom_planta / 1000 * 1.12)
        ax.set_xlabel("Hora del día")
        ax.set_ylabel("Potencia [MW]")
        ax.legend(loc="lower center", fontsize=8)
        guardar_fig(c, fig, "06a_dia_con_recorte.png")

        sub = d.iloc[idx[fecha]]
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.plot(
            sub["hora"],
            sub["p_planta"] / 1000,
            color="#ff7f0e",
            lw=6,
            alpha=0.45,
            label="Potencia total generada (suma de inversores)",
        )
        ax.plot(
            sub["hora"],
            sub["medidor"] / 1000,
            color="#1f77b4",
            lw=1.8,
            label="Potencia exportada (medidor)",
        )
        ax.set_xlim(4, 21)
        fmt_hora_eje(ax)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Hora del día")
        ax.set_ylabel("Potencia [MW]")
        ax.legend(loc="lower center", title=f"Día {fecha:%Y-%m-%d}")
        guardar_fig(c, fig, "06d_ejemplo_recorte_exportada_vs_generada.png")
        guardar_csv(
            c,
            pd.DataFrame(
                {
                    "hora": sub["hora"].values,
                    "potencia_inversores_kW": sub["p_planta"].values,
                    "potencia_exportada_kW": sub["medidor"].values,
                }
            ),
            "06d_ejemplo_recorte_dia.csv",
        )

    grid = np.arange(0, 8761)
    curv = {"horas_acumuladas": grid}
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for k, etq in c.etiquetas_ano.items():
        s = np.sort(d.loc[d["ano_op"] == k, "p_exp"].dropna().to_numpy())[::-1]
        if len(s) == 0:
            continue
        horas = np.arange(1, len(s) + 1) * c.dt_h
        h_lim = (s >= umb).sum() * c.dt_h
        ax.plot(horas, s / 1000, lw=2, label=f"{etq}: {h_lim:.0f} h en el límite")
        curv[f"potencia_kW_ano{k}"] = np.interp(grid, horas, s)
    ax.axhline(c.p_limite / 1000, color="red", ls=":", lw=1)
    ax.set_xlabel("Horas acumuladas del año (ordenadas de mayor a menor potencia)")
    ax.set_ylabel("Potencia exportada [MW]")
    ax.legend()
    guardar_fig(c, fig, "06b_curva_duracion.png")
    guardar_csv(c, pd.DataFrame(curv), "06c_curva_duracion_potencia.csv")

    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.bar(mens["mes"], mens["horas_en_limite"], color="#9ecae1")
    ax.set_ylabel("Horas en el límite de exportación")
    ax.tick_params(axis="x", rotation=90)
    ax2 = ax.twinx()
    ax2.plot(
        mens["mes"], mens["energia_recortada_max_MWh"], color="#d62728", marker="o"
    )
    ax2.set_ylabel("Cota superior de energía recortada [MWh]", color="#d62728")
    ax2.grid(False)
    guardar_fig(c, fig, "06c_recorte_mensual.png")


# --------------------------------------------------------------------------- #
# 07. Comparación entre inversores
# --------------------------------------------------------------------------- #
def paso_inversores(c: Ctx):
    d, inv, N = c.d, c.inv, c.n_inv
    full = d["n_rep"] == N
    invf, df_ = inv.loc[full], d.loc[full]
    energia = invf.mul(c.dt_h)

    e_ano = energia.groupby(df_["ano_op"]).sum() / 1000
    tabla = pd.DataFrame(
        {"inversor": inv.columns, "bloque": [int(x.split(".")[0]) for x in inv.columns]}
    )
    for k in e_ano.index:
        tabla[f"energia_ano{int(k)}_MWh"] = e_ano.loc[k].reindex(inv.columns).values
    total = energia.sum() / 1000
    tabla["energia_total_MWh"] = total.reindex(inv.columns).values
    tabla["desvio_pct_vs_media_flota"] = (
        tabla["energia_total_MWh"] / tabla["energia_total_MWh"].mean() - 1
    ) * 100
    tabla["ranking_1_mejor"] = (
        tabla["desvio_pct_vs_media_flota"].rank(ascending=False).astype(int)
    )

    mediana = invf.median(axis=1)
    prod = mediana > UMBRAL_INV_PRODUCTIVO * c.p_inv_nom
    iv = invf.loc[prod]
    caido = iv < UMBRAL_INV_CERO_KW
    tabla["disponibilidad_pct"] = ((1 - caido.mean()) * 100).reindex(inv.columns).values
    tabla["horas_en_cero_con_flota_produciendo"] = (
        (caido.sum() * c.dt_h).reindex(inv.columns).values
    )
    tabla["pct_intervalos_bajo_50pct_de_la_mediana"] = (
        (iv.lt(0.5 * mediana[prod], axis=0).mean() * 100).reindex(inv.columns).values
    )
    tabla["pct_intervalos_sin_dato"] = (
        (inv.isna().mean() * 100).reindex(inv.columns).values
    )
    guardar_csv(c, tabla, "07_energia_por_inversor.csv")
    c.res["tabla_inv"] = tabla

    em = energia.groupby(df_["mes"]).sum()
    desv = em.div(em.mean(axis=1), axis=0).sub(1).mul(100)
    guardar_csv(
        c, desv.T.rename_axis("inversor"), "07b_inversor_mes_desvio_pct.csv", index=True
    )

    colores = [COLOR_BLOQUE.get(b, "gray") for b in tabla["bloque"]]
    x = np.arange(N)

    fig, ax = plt.subplots(2, 1, figsize=(14, 9))
    for k in e_ano.index:
        ax[0].plot(
            x,
            tabla[f"energia_ano{int(k)}_MWh"],
            "o",
            ms=5,
            label=c.etiquetas_ano[int(k)],
        )
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(tabla["inversor"], rotation=90)
    ax[0].set_ylabel("Energía [MWh]")
    ax[0].legend()
    orden = tabla.sort_values("desvio_pct_vs_media_flota", ascending=False)
    ax[1].bar(
        range(N),
        orden["desvio_pct_vs_media_flota"],
        color=[COLOR_BLOQUE.get(b, "gray") for b in orden["bloque"]],
    )
    ax[1].set_xticks(range(N))
    ax[1].set_xticklabels(orden["inversor"], rotation=90)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_ylabel("Desvío vs. media de la flota [%]")
    ax[1].legend(
        handles=[
            Patch(color=COLOR_BLOQUE[b], label=f"Bloque {b}")
            for b in sorted(set(tabla["bloque"]))
        ]
    )
    fig.tight_layout()
    guardar_fig(c, fig, "07a_energia_por_inversor.png")

    M = desv.T.values
    v = max(2.0, float(np.nanpercentile(np.abs(M), 98)))
    fig, ax = plt.subplots(figsize=(13, 10))
    im = ax.imshow(M, aspect="auto", cmap="RdBu", vmin=-v, vmax=v)
    ax.set_xticks(range(len(desv.index)))
    ax.set_xticklabels(desv.index, rotation=90)
    ax.set_yticks(range(N))
    ax.set_yticklabels(inv.columns, fontsize=7)
    cambio = [
        i - 0.5
        for i in range(1, N)
        if tabla["bloque"].iloc[i] != tabla["bloque"].iloc[i - 1]
    ]
    for y in cambio:
        ax.axhline(y, color="k", lw=1)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Desvío vs. media de la flota [%]", pad=0.01)
    guardar_fig(c, fig, "07b_mapa_calor_inversor_mes.png")

    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.bar(x, 100 - tabla["disponibilidad_pct"], color=colores)
    ax.set_xticks(x)
    ax.set_xticklabels(tabla["inversor"], rotation=90)
    ax.set_ylabel("% de intervalos productivos en ~0 kW")
    ax.legend(
        handles=[
            Patch(color=COLOR_BLOQUE[b], label=f"Bloque {b}")
            for b in sorted(set(tabla["bloque"]))
        ]
    )
    guardar_fig(c, fig, "07c_disponibilidad_inversores.png")

    xm = inv.copy()
    xm.loc[~full, :] = np.nan
    prod_all = xm.median(axis=1) > UMBRAL_PRODUCCION * c.p_inv_nom
    dp = xm.diff().loc[prod_all]
    corr = dp.corr()
    guardar_csv(
        c,
        corr.rename_axis("inversor"),
        "07c_correlacion_rampas_inversores.csv",
        index=True,
    )
    fig, ax = plt.subplots(figsize=(9.5, 8.5))
    im = ax.imshow(
        corr.values, cmap="viridis", vmin=float(np.nanmin(corr.values)), vmax=1
    )
    ax.set_xticks(range(N))
    ax.set_xticklabels(inv.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(N))
    ax.set_yticklabels(inv.columns, fontsize=6)
    for y in cambio:
        ax.axhline(y, color="w", lw=1)
        ax.axvline(y, color="w", lw=1)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Correlación", pad=0.01)
    guardar_fig(c, fig, "07d_correlacion_rampas.png")


# --------------------------------------------------------------------------- #
# 08. Validación medidor vs. suma de inversores
# --------------------------------------------------------------------------- #
def paso_validacion(c: Ctx):
    d = c.d
    ok = d["medidor_raw"].notna() & d["p_suma_completa"].notna()
    v = d.loc[ok, ["mes", "p_suma_completa", "medidor_raw"]].rename(
        columns={"p_suma_completa": "inv", "medidor_raw": "med"}
    )
    v["e_inv"] = v["inv"] * c.dt_h / 1000
    v["e_med"] = v["med"] * c.dt_h / 1000
    mens = (
        v.groupby("mes")
        .agg(
            intervalos=("inv", "size"),
            energia_inversores_MWh=("e_inv", "sum"),
            energia_medidor_MWh=("e_med", "sum"),
        )
        .reset_index()
    )
    mens["medidor_sobre_inversores"] = (
        mens["energia_medidor_MWh"] / mens["energia_inversores_MWh"]
    )
    mens["diferencia_pct"] = (mens["medidor_sobre_inversores"] - 1) * 100
    guardar_csv(c, mens, "08_validacion_mensual.csv")

    vv = v[v["inv"] > UMBRAL_PRODUCCION * c.p_nom_planta].copy()
    vv["nivel"] = pd.cut(vv["inv"] / c.p_nom_planta, np.arange(0.05, 1.10, 0.05))
    niv = (
        vv.groupby("nivel", observed=True)
        .agg(
            intervalos=("inv", "size"),
            suma_inv_kW=("inv", "sum"),
            suma_med_kW=("med", "sum"),
        )
        .reset_index()
    )
    niv["medidor_sobre_inversores"] = niv["suma_med_kW"] / niv["suma_inv_kW"]
    niv["centro_nivel_pct_nominal"] = [
        (iv.left + iv.right) / 2 * 100 for iv in niv["nivel"]
    ]
    niv["nivel"] = niv["nivel"].astype(str)
    guardar_csv(
        c,
        niv.drop(columns=["suma_inv_kW", "suma_med_kW"]),
        "08b_validacion_por_nivel_potencia.csv",
    )

    ratio_e = vv["e_med"].sum() / vv["e_inv"].sum()
    r = np.corrcoef(vv["inv"], vv["med"])[0, 1]
    vmax = float(max(vv["inv"].max(), vv["med"].max())) / 1000 * 1.02
    fig, ax = plt.subplots(figsize=(7.5, 7))
    h = ax.hist2d(
        vv["inv"] / 1000,
        vv["med"] / 1000,
        bins=150,
        range=[[0, vmax], [0, vmax]],
        cmin=1,
        norm=LogNorm(),
        cmap="viridis",
    )
    ax.plot([0, vmax], [0, vmax], "r--", lw=1, label="y = x")
    ax.set_xlabel("Suma de inversores [MW]")
    ax.set_ylabel("Medidor (exportada) [MW]")
    ax.text(
        0.03,
        0.95,
        f"Energía medidor / inversores = {ratio_e:.4f}\nCorrelación = {r:.4f}",
        transform=ax.transAxes,
        va="top",
        bbox=dict(fc="white", alpha=0.8, ec="none"),
    )
    ax.legend(loc="lower right")
    ax.set_aspect("equal")
    fig.colorbar(h[3], ax=ax, label="Cantidad de intervalos")
    guardar_fig(c, fig, "08a_validacion_scatter.png")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(mens["mes"], mens["medidor_sobre_inversores"], marker="o")
    ax[0].axhline(1, color="k", lw=0.8)
    ax[0].tick_params(axis="x", rotation=90)
    ax[0].set_ylabel("Energía medidor / energía inversores")
    ax[1].plot(
        niv["centro_nivel_pct_nominal"],
        niv["medidor_sobre_inversores"],
        marker="o",
        color="#ff7f0e",
    )
    ax[1].axhline(1, color="k", lw=0.8)
    ax[1].set_xlabel("Nivel de potencia [% de la nominal de inversores]")
    ax[1].set_ylabel("Medidor / inversores")
    fig.tight_layout()
    guardar_fig(c, fig, "08b_validacion_ratio.png")


# --------------------------------------------------------------------------- #
# 09. Variabilidad (rampas)
# --------------------------------------------------------------------------- #
def paso_rampas(c: Ctx):
    d = c.d
    full = d["n_rep"] == c.n_inv
    p = d["p_planta"].where(full)
    prod = p > UMBRAL_PRODUCCION * c.p_nom_planta
    est = d["estacion"]

    filas, dp_por_h = [], {}
    for hor in (5, 30):
        k = max(1, int(round(hor / c.paso_min)))
        dp = (p - p.shift(k)) / c.p_nom_planta * 100
        valido = prod | prod.shift(k, fill_value=False)
        dp = dp.where(valido)
        dp_por_h[hor] = dp
        grupos = [("Todo el período", dp)] + [
            (e, dp.where(est == e)) for e in ORDEN_ESTACIONES
        ]
        for nombre, s in grupos:
            a = s.abs().dropna()
            if a.empty:
                continue
            filas.append(
                dict(
                    horizonte_min=hor,
                    grupo=nombre,
                    n=len(a),
                    p50_abs_pct=a.quantile(0.5),
                    p90_abs_pct=a.quantile(0.9),
                    p99_abs_pct=a.quantile(0.99),
                    p999_abs_pct=a.quantile(0.999),
                    max_abs_pct=a.max(),
                    pct_intervalos_mayor_10pct=(a > 10).mean() * 100,
                )
            )
    tabla = pd.DataFrame(filas)
    guardar_csv(c, tabla, "09_rampas_percentiles.csv")

    dp5 = dp_por_h[5].dropna()
    orden = dp5.abs().sort_values(ascending=False)
    elegidos = []
    for t in orden.index:
        if all(abs((t - u) / pd.Timedelta(hours=1)) >= 1 for u in elegidos):
            elegidos.append(t)
        if len(elegidos) >= 20:
            break
    ev = pd.DataFrame(
        {
            "fecha_hora": elegidos,
            "cambio_pct_nominal": [dp5[t] for t in elegidos],
            "cambio_kW": [dp5[t] * c.p_nom_planta / 100 for t in elegidos],
            "potencia_despues_kW": [p[t] for t in elegidos],
        }
    )
    guardar_csv(c, ev, "09b_rampas_mayores_eventos.csv")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for hor, col in ((5, "#1f77b4"), (30, "#ff7f0e")):
        s = dp_por_h[hor].dropna()
        ax[0].hist(
            s,
            bins=np.linspace(-40, 40, 161),
            alpha=0.6,
            color=col,
            label=f"Cambio en {hor} min",
        )
    ax[0].set_yscale("log")
    ax[0].set_xlabel("Cambio de potencia [% de la potencia nominal de inversores]")
    ax[0].set_ylabel("Cantidad de intervalos (escala log)")
    ax[0].set_xlim(-40, 40)
    ax[0].legend()
    sub = tabla[tabla["grupo"].isin(ORDEN_ESTACIONES)]
    ancho = 0.38
    for i, (hor, col) in enumerate(((5, "#1f77b4"), (30, "#ff7f0e"))):
        s = (
            sub[sub["horizonte_min"] == hor]
            .set_index("grupo")
            .reindex([e for e in ORDEN_ESTACIONES if e in set(sub["grupo"])])
        )
        ax[1].bar(
            np.arange(len(s)) + (i - 0.5) * ancho,
            s["p99_abs_pct"],
            ancho,
            color=col,
            label=f"{hor} min",
        )
        ax[1].set_xticks(np.arange(len(s)))
        ax[1].set_xticklabels(s.index)
    ax[1].set_ylabel("Percentil 99 de |rampa| [% nominal]")
    ax[1].legend()
    fig.tight_layout()
    guardar_fig(c, fig, "09_rampas_histograma.png")


# --------------------------------------------------------------------------- #
# 10. Tiempo en cada nivel de potencia (por estación y por mes)
# --------------------------------------------------------------------------- #
def _tabla_bandas(serie_kw, p_nom, clave, grupos, fechas=None, dt_h=None):
    pct = serie_kw / p_nom * 100
    ok = pct.notna()
    pct, clave = pct[ok], clave[ok]
    banda = pd.cut(pct, BANDAS_LIMITES, labels=BANDAS_ETIQ, right=False)
    cuenta = pd.crosstab(clave, banda).reindex(columns=BANDAS_ETIQ, fill_value=0)
    total = cuenta.sum(axis=1)
    pcts = cuenta.div(total, axis=0) * 100
    pcts.columns = BANDAS_COL
    out = pcts.copy()
    if fechas is None:
        horas_ref = 24.0
    else:
        horas_ref = (
            total * dt_h / fechas[ok].groupby(clave).nunique().reindex(total.index)
        )
        out["horas_diurnas_promedio_por_dia"] = horas_ref
    for col_pct, col_h in zip(BANDAS_COL, BANDAS_HORAS):
        out[col_h] = pcts[col_pct] / 100 * horas_ref
    out["pct_en_cero_(incluido_en_0_25)"] = (pct <= 0).groupby(clave).mean().reindex(
        out.index
    ) * 100
    out["intervalos_validos"] = total
    return out.reindex(grupos)


def _grafica_bandas(
    c: Ctx, tab_est, tab_mes, p_nom, nombre_png, ylabel="% de las 24 h del día"
):
    fig, ax = plt.subplots(
        1, 2, figsize=(14, 5), sharey=True, gridspec_kw={"width_ratios": [4, 12]}
    )
    for a, tab in ((ax[0], tab_est), (ax[1], tab_mes)):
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
                        fontsize=8,
                        color="white" if colr == BANDAS_COLORES[-1] else "black",
                    )
            base = base + v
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
        title=f"Potencia como % de la nominal (100 % = {miles(p_nom)} kW)",
    )
    fig.tight_layout()
    guardar_fig(c, fig, nombre_png)


def paso_niveles_potencia(c: Ctx):
    d = c.d
    mes_num = d["mes"].str[5:7].astype(int)
    est_orden = [e for e in ORDEN_ESTACIONES if e in set(d["estacion"])]
    meses_orden = [m for m in range(1, 13) if m in set(mes_num)]
    y24 = "% de las 24 h del día"
    ydia = "% de las horas diurnas"
    casos = (
        (
            "inversores",
            d["p_planta"],
            c.p_nom_planta,
            "10a",
            "10b",
            "10a_niveles_potencia_inversores.png",
            y24,
            False,
        ),
        (
            "medidor",
            d["medidor"],
            c.p_limite,
            "10c",
            "10d",
            "10b_niveles_potencia_medidor.png",
            y24,
            False,
        ),
        (
            "medidor_diurno",
            d["medidor"].where(d["diurno"]),
            c.p_limite,
            "10e",
            "10f",
            "10c_niveles_potencia_medidor_diurno.png",
            ydia,
            True,
        ),
    )
    for nombre, serie, p_nom, pref_est, pref_mes, png, ylabel, solo_dia in casos:
        kw = dict(fechas=d["fecha"], dt_h=c.dt_h) if solo_dia else {}
        te = _tabla_bandas(serie, p_nom, d["estacion"], est_orden, **kw)
        tm = _tabla_bandas(serie, p_nom, mes_num, meses_orden, **kw)
        tm.index = [MESES_ES[m - 1] for m in tm.index]
        guardar_csv(
            c,
            te.rename_axis("estacion").reset_index(),
            f"{pref_est}_nivel_potencia_{nombre}_por_estacion.csv",
        )
        guardar_csv(
            c,
            tm.rename_axis("mes").reset_index(),
            f"{pref_mes}_nivel_potencia_{nombre}_por_mes.csv",
        )
        _grafica_bandas(c, te, tm, p_nom, png, ylabel)


# --------------------------------------------------------------------------- #
# 00. KPIs resumen
# --------------------------------------------------------------------------- #
def paso_kpis(c: Ctx):
    d, diario = c.d, c.res["diario"]
    rd = c.res.get("recorte_dia", pd.DataFrame())
    periodos = list(c.etiquetas_ano.items()) + [(None, "Total")]
    tabla: dict = {}

    def poner(ind, unidad, per, val):
        if isinstance(val, (float, np.floating)):
            val = round(float(val), 2) if np.isfinite(val) else np.nan
        tabla.setdefault((ind, unidad), {})[per] = val

    for k, etq in periodos:
        dd = d if k is None else d[d["ano_op"] == k]
        di = diario if k is None else diario[diario["ano_op"] == k]
        rr = rd if (k is None or rd.empty) else rd[rd["ano_op"] == k]
        horas = len(dd) * c.dt_h
        e_gen, e_exp = (
            di["energia_generada_MWh"].sum(),
            di["energia_exportada_MWh"].sum(),
        )
        poner("Días analizados", "días", etq, len(di))
        poner("Energía generada (suma de inversores)", "MWh", etq, e_gen)
        poner("Energía exportada (medidor)", "MWh", etq, e_exp)
        poner(
            "Potencia pico de la planta (inversores)", "kW", etq, dd["p_planta"].max()
        )
        poner("Potencia pico exportada (medidor)", "kW", etq, dd["medidor"].max())
        poner(
            "Factor de capacidad s/ potencia nominal de inversores",
            "%",
            etq,
            e_gen * 1000 / (c.p_nom_planta * horas) * 100,
        )
        poner(
            "Factor de capacidad s/ límite de exportación",
            "%",
            etq,
            e_exp * 1000 / (c.p_limite * horas) * 100,
        )
        poner(
            "Horas equivalentes anuales (energía anual / potencia nominal)",
            "kWh/kW·año",
            etq,
            e_gen * 1000 / c.p_nom_planta / (horas / 8760),
        )
        poner("Energía media diaria", "MWh/día", etq, e_gen / max(len(di), 1))
        if len(di):
            ok = di[di["cobertura_inversores"] >= COBERTURA_MIN_DIA]
            base = ok if len(ok) else di
            i = base["energia_generada_MWh"].idxmax()
            poner(
                "Día récord de energía",
                "fecha (MWh)",
                etq,
                f"{base.loc[i, 'fecha']:%Y-%m-%d} ({base.loc[i, 'energia_generada_MWh']:.1f})",
            )
        for est in ORDEN_ESTACIONES:
            s = di.loc[di["estacion"] == est, "energia_generada_MWh"]
            poner(
                f"Energía media diaria en {est.lower()}",
                "MWh/día",
                etq,
                s.mean() if len(s) else np.nan,
            )
        poner("Días con recorte por límite de exportación", "días", etq, len(rr))
        poner(
            "Horas en el límite de exportación",
            "h",
            etq,
            rr["horas_en_limite"].sum() if len(rr) else 0.0,
        )
        perd_max = rr["energia_recortada_max_MWh"].sum() if len(rr) else 0.0
        poner(
            "Energía recortada: cota superior (todos los días con recorte)",
            "MWh",
            etq,
            perd_max,
        )
        poner(
            "  como % de (exportada + cota superior)",
            "%",
            etq,
            perd_max / (e_exp + perd_max) * 100 if e_exp else np.nan,
        )
        poner(
            "Intervalos con algún inversor sin dato",
            "%",
            etq,
            (dd["n_rep"] < c.n_inv).mean() * 100,
        )

    cols = [etq for _, etq in periodos]
    filas = [
        {"indicador": ind, "unidad": un, **{col: vals.get(col) for col in cols}}
        for (ind, un), vals in tabla.items()
    ]
    df = pd.DataFrame(filas)
    guardar_csv(c, df, "00_kpis_resumen.csv")

    def f(x):
        if isinstance(x, (int, np.integer)):
            return f"{x:,}"
        if isinstance(x, (float, np.floating)):
            return "-" if np.isnan(x) else f"{x:,.1f}"
        return str(x) if x is not None else "-"

    print("\n" + "=" * 100 + "\nRESUMEN (KPIs)\n" + "=" * 100)
    print(df.map(f).to_string(index=False))


# --------------------------------------------------------------------------- #
# Programa principal
# --------------------------------------------------------------------------- #
def parse_args():
    ap = argparse.ArgumentParser(
        description="Análisis de planta fotovoltaica (SCADA).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--medidor", help="CSV de potencia activa exportada (medidor)")
    ap.add_argument("--inversores", help="CSV de potencia activa por inversor")
    ap.add_argument(
        "--salida",
        default=None,
        help="carpeta de salida (por defecto resultados/ e imagenes/planta_real/analisis_potencia)",
    )
    ap.add_argument(
        "--potencia-inversor",
        type=float,
        default=215.0,
        help="potencia AC nominal por inversor [kW]",
    )
    ap.add_argument(
        "--limite-exportacion",
        type=float,
        default=10000.0,
        help="límite de exportación [kW]",
    )
    ap.add_argument("--hemisferio", choices=["sur", "norte"], default="sur")
    ap.add_argument(
        "--dias-comparar",
        nargs="+",
        metavar="AAAA-MM-DD",
        help="días a superponer en la gráfica 02",
    )
    ap.add_argument(
        "--dia-recorte",
        metavar="AAAA-MM-DD",
        help="día a mostrar en las gráficas 06a y 06d",
    )
    ap.add_argument(
        "--excel-es",
        action="store_true",
        help="CSV con ';' y coma decimal (Excel en español)",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    c = preparar(args)
    pasos = [
        ("Calidad de datos", paso_calidad),
        ("Tabla diaria", paso_diario),
        ("Día despejado vs. nublado", paso_dias_tipicos),
        ("Perfil típico por estación", paso_perfil_estacional),
        ("Mapas de calor", paso_mapas_calor),
        ("Energía mensual y diaria", paso_energia),
        ("Recorte por límite de exportación", paso_recorte),
        ("Comparación entre inversores", paso_inversores),
        ("Validación medidor vs. inversores", paso_validacion),
        ("Variabilidad (rampas)", paso_rampas),
        ("Tiempo por nivel de potencia", paso_niveles_potencia),
        ("Indicadores resumen (KPIs)", paso_kpis),
    ]
    for i, (nombre, fn) in enumerate(pasos, 1):
        print(f"[{i}/{len(pasos)}] {nombre} ...")
        try:
            fn(c)
        except Exception:
            print(
                f"  AVISO: falló el paso '{nombre}'. Se continúa con el resto. Detalle:"
            )
            traceback.print_exc()
    print(f"\nListo. Se generaron {len(c.archivos)} archivos en:\n  {c.dir_salida}")
    for a in sorted(c.archivos):
        print("   -", a)


if __name__ == "__main__":
    main()
