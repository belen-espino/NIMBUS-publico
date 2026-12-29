"""Control de calidad de la temperatura ambiente (dos sensores) y combinacion.

Uso:
    python filtrar_temp_ambiente.py archivo.csv

Genera:
    resultados/planta_real/temperatura/tab_criterios_Tamb.tex   % descartado por criterio y sensor
    resultados/planta_real/temperatura/tab_casos_Tamb.tex       % de registros segun sensores validos
    imagenes/planta_real/temperatura/fig_Tamb_control_calidad.png   serie temporal tras el control
    imagenes/planta_real/temperatura/fig_Tamb_casos_mes.png         casos por mes
    Datos/Datos_procesados/Tamb_combinada.csv   serie final (NaN donde no se evalua el modelo)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAM_FUENTE = 12  # tamaño del texto de las figuras [pt]
plt.rcParams.update({"font.size": TAM_FUENTE})

# ---------------------------------------------------------------- parametros
COL1 = f"{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)"
COL2 = f"{NOMBRE_PLANTA} - Meteo CT2 - METEO TEMPERATURA AMBIENTE (ºC)"
PASO = "5min"
T_MIN, T_MAX = -15.0, 50.0  # rango fisicamente plausible [grados C]
N_CONST = 12  # >= 12 registros iguales seguidos (1 h) = constante
DT_MAX = 5.0  # salto maximo entre registros consecutivos [grados C]
# Opcional: serie booleana (indice de fechas) para calcular los porcentajes solo
# sobre un subconjunto (por ejemplo, los instantes con GTI >= 400 W/m2).
MASCARA_BASE = None
RUTA = rutas.TEMPERATURAS
DIR_RES = rutas.RESULTADOS / "planta_real" / "temperatura"
DIR_IMG = rutas.IMAGENES / "planta_real" / "temperatura"


def runs_constantes(s, n):
    """True donde el valor pertenece a una racha de >= n valores iguales."""
    grupo = (s != s.shift()).cumsum()
    largo = s.groupby(grupo).transform("size")
    return (largo >= n) & s.notna()


def filtrar(s):
    """Aplica los criterios en secuencia. Devuelve (serie_valida, descartes)
    donde descartes es un dict criterio -> cantidad de registros eliminados."""
    desc = {}
    v = s.copy()

    desc["Registro ausente"] = int(v.isna().sum())

    m = v.notna() & ((v < T_MIN) | (v > T_MAX))
    desc["Fuera de rango físico"] = int(m.sum())
    v[m] = np.nan

    m = v == 0.0
    desc["Valor igual a cero"] = int(m.sum())
    v[m] = np.nan

    return v, desc


def listar_rachas(s, n=N_CONST):
    """Rachas de >= n registros consecutivos con el mismo valor."""
    grupo = (s != s.shift()).cumsum()
    t = s.index.to_series()
    rachas = pd.DataFrame({
        "valor": s.groupby(grupo).first(),
        "inicio": t.groupby(grupo).first(),
        "fin": t.groupby(grupo).last(),
        "registros": s.groupby(grupo).size(),
    })
    rachas = rachas[(rachas.registros >= n) & rachas.valor.notna()]
    rachas["horas"] = rachas.registros * pd.Timedelta(PASO) / pd.Timedelta(
        "1h")
    return rachas.reset_index(drop=True)


def main():
    df = pd.read_csv(RUTA, parse_dates=["Fecha"],
                     index_col="Fecha").sort_index()
    df = df[~df.index.duplicated(keep="first")]
    idx = pd.date_range(df.index[0], df.index[-1], freq=PASO)
    df = df.reindex(idx)  # los instantes faltantes quedan como NaN

    base = df.index if MASCARA_BASE is None else MASCARA_BASE[
        MASCARA_BASE].index
    N = len(base)

    v1, d1 = filtrar(df[COL1])
    v2, d2 = filtrar(df[COL2])
    v1, v2 = v1.loc[base], v2.loc[base]
    # recalcular descartes sobre la base elegida
    if MASCARA_BASE is not None:
        v1, d1 = filtrar(df[COL1].loc[base])
        v2, d2 = filtrar(df[COL2].loc[base])

    # ------------------------------------------------ tabla de criterios
    filas = []
    for k in d1:
        filas.append((k, 100 * d1[k] / N, 100 * d2[k] / N))
    tot1 = 100 * sum(d1.values()) / N
    tot2 = 100 * sum(d2.values()) / N
    tabla = pd.DataFrame(filas, columns=["Criterio", "CT1", "CT2"])
    with open(rutas.carpeta(DIR_RES) / "tab_criterios_Tamb.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{table}[htbp]\n\\centering\n")
        f.write(
            "\\caption{Porcentaje de registros de temperatura ambiente "
            "descartados en cada criterio, respecto del total de registros.}\n"
        )
        f.write(
            "\\label{tab:criterios_Tamb}\n\\begin{tabular}{lrr}\n\\hline\n")
        f.write("\\textbf{Criterio} & \\textbf{Sensor CT1 (\\%)} & "
                "\\textbf{Sensor CT2 (\\%)} \\\\\n\\hline\n")
        for _, r in tabla.iterrows():
            f.write(f"{r.Criterio} & {r.CT1:.2f} & {r.CT2:.2f} \\\\\n")
        f.write("\\hline\n")
        f.write(f"Total descartado & {tot1:.2f} & {tot2:.2f} \\\\\n")
        f.write(f"Válidos & {100 - tot1:.2f} & {100 - tot2:.2f} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n\\end{table}\n")

    # ------------------------------------------------ combinacion y casos
    ok1, ok2 = v1.notna(), v2.notna()
    caso = np.select([ok1 & ok2, ok1 & ~ok2, ~ok1 & ok2],
                     ["Ambos", "Solo CT1", "Solo CT2"],
                     default="Ninguno")
    caso = pd.Series(caso, index=v1.index)
    comb = pd.concat([v1, v2], axis=1).mean(axis=1,
                                            skipna=True)  # NaN si ninguno
    comb.name = "Tamb_C"
    comb.to_csv(rutas.DATOS_PROCESADOS / "Tamb_combinada.csv")

    cuenta = caso.value_counts().reindex(
        ["Ambos", "Solo CT1", "Solo CT2", "Ninguno"], fill_value=0)
    acciones = {
        "Ambos": "Promedio de ambos sensores",
        "Solo CT1": "Se usa CT1",
        "Solo CT2": "Se usa CT2",
        "Ninguno": "Dato descartado, el modelo no se evalúa"
    }
    with open(rutas.carpeta(DIR_RES) / "tab_casos_Tamb.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{table}[htbp]\n\\centering\n")
        f.write("\\caption{Porcentaje de registros según los sensores de "
                "temperatura ambiente válidos y tratamiento aplicado.}\n")
        f.write("\\label{tab:casos_Tamb}\n\\begin{tabular}{llr}\n\\hline\n")
        f.write("\\textbf{Sensores válidos} & \\textbf{Tratamiento} & "
                "\\textbf{Registros (\\%)} \\\\\n\\hline\n")
        for k, n in cuenta.items():
            f.write(f"{k} & {acciones[k]} & {100 * n / N:.2f} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n\\end{table}\n")

    # ------------------------------------------------ figuras
    rutas.carpeta(DIR_IMG)

    fig, a = plt.subplots(figsize=(9, 3.5), constrained_layout=True)
    a.plot(v1.index, v1, lw=0.4, color="tab:blue", label="EM1")
    a.plot(v2.index, v2, lw=0.4, color="tab:orange", alpha=0.8, label="EM2")
    a.set_ylabel("Temperatura ambiente (°C)")
    leg = a.legend(loc="upper right", ncol=2)
    for h in leg.get_lines():
        h.set_linewidth(2)
    a.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
    a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y-%m"))
    fig.savefig(DIR_IMG / "fig_Tamb_control_calidad.png", dpi=200)
    plt.close(fig)

    mes = caso.groupby([caso.index.to_period("M"),
                        caso]).size().unstack(fill_value=0)
    mes = mes.reindex(columns=["Ambos", "Solo CT1", "Solo CT2", "Ninguno"],
                      fill_value=0)
    mes.columns = ["Ambos", "Solo EM1", "Solo EM2", "Ninguno"]
    mes = 100 * mes.div(mes.sum(axis=1), axis=0)
    mes.index = mes.index.astype(str)
    fig, b = plt.subplots(figsize=(9, 3.5), constrained_layout=True)
    mes.plot.bar(stacked=True,
                 ax=b,
                 width=0.85,
                 color=["tab:green", "tab:blue", "tab:orange", "tab:red"])
    b.set_ylabel("Registros del mes (%)")
    b.set_xlabel("Mes")
    b.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    plt.setp(b.get_xticklabels(),
             rotation=45,
             ha="right",
             rotation_mode="anchor")
    fig.savefig(DIR_IMG / "fig_Tamb_casos_mes.png", dpi=200)
    plt.close(fig)

    print(tabla.to_string(index=False))
    print((100 * cuenta / N).round(2).to_string())

    # for nombre, col in (("EM1", COL1), ("EM2", COL2)):
    #     r = listar_rachas(df[col])
    #     print(f"\n{nombre}: {len(r)} rachas constantes")
    #     print(r.to_string())
    #     print(
    #         r.groupby("valor")["registros"].sum().sort_values(
    #             ascending=False).to_string())


if __name__ == "__main__":
    main()
