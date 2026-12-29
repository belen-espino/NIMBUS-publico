import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

# =============================================================================
# NIMBUS PROJECT - DEPARTAMENTO DE ENERGÍA SOLAR
# ARCHIVO: equipos/inversor/ModeloINVPdcte.py
# LÓGICA DE CALIBRACIÓN DINÁMICA DEL MODELO DE INVERSOR PIECEWISE-SANDIA
# =============================================================================

import os
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize
import matplotlib.pyplot as plt  # Importación para la visualización gráfica

import os

import config

# Parámetros fijos de diseño obtenidos de la hoja de especificaciones técnicas
PACO = config.P_ac_nominal_inv  # Potencia máxima de salida AC nominal [W]
VDCO = config.V_dco_inv  # Tensión de referencia de entrada DC [V]
PSO = config.P_so_inv  # Potencia de pérdidas parásitas en el arranque [W]

# Fijación analítica de PDCO basada en la eficiencia máxima del inversor (99.0%)
PDCO = PACO / 0.7  # Aprox. 217171.72 W para PACO = 215000 W


def modelo_sandia_explicito(X, c0, c1, c2, c3):
    """
    Representación analítica explícita de la ecuación empírica de Sandia
    para la determinación de la potencia activa AC de salida.
    Se fija PDCO como variable de diseño externa para estabilizar la regresión.
    """
    pdc, vdc = X
    delta_v = vdc - VDCO

    A = PDCO * (1.0 + c1 * delta_v)
    B = PSO * (1.0 + c2 * delta_v)
    C = c0 * (1.0 + c3 * delta_v)

    # Estabilización numérica del denominador para evitar singularidades por división entre cero
    diff_ab = A - B
    denominador = np.where(diff_ab == 0, 1e-6, diff_ab)

    termino_lineal = (PACO / denominador) - (C * denominador)
    pac_calculada = termino_lineal * (pdc - B) + C * ((pdc - B) ** 2)

    return np.where(pdc < B, 0.0, pac_calculada)


def ajustar_tramo_local(df_sub):
    """
    Ejecuta la regresión no lineal por mínimos cuadrados en un subdominio
    específico de potencia operativa DC.
    """
    if len(df_sub) < 15:  # Restricción de consistencia estadística mínima
        return None, np.inf

    xdata = (df_sub["Pdc"].values, df_sub["Vdc"].values)
    ydata = df_sub["Pac"].values

    try:
        # Se remueve el parámetro de potencia DC del vector de optimización
        p0_params = [1e-6, 0.0, 0.0, -0.001]
        bounds_inf = [-1e-3, -0.01, -5, -1]
        bounds_sup = [1e-3, 0.01, 1e-4, 1]

        popt, _ = curve_fit(
            modelo_sandia_explicito,
            xdata,
            ydata,
            p0=p0_params,
            bounds=(bounds_inf, bounds_sup),
            maxfev=20000,
        )
        pred = modelo_sandia_explicito(xdata, *popt)
        ssr = np.sum((ydata - pred) ** 2)
        return popt, ssr
    except:
        return None, np.inf


def obtener_parametros_optimos_inversor(ruta_csv=None):
    """
    Ejecuta la optimización global del RMSE variando las fronteras de los tramos
    mediante el algoritmo Nelder-Mead. Retorna los parámetros idénticos al modelo original.
    """
    if ruta_csv is None:
        ruta_csv = rutas.DATOS_INVERSOR / "obsoletos" / "curvas_930_1080_1200_215kW.csv"

    # Verificación preventiva de existencia de la base de datos
    if not os.path.exists(ruta_csv):
        raise FileNotFoundError(
            f"Error crítico en NIMBUS: No se encontró el archivo CSV en: {ruta_csv}"
        )

    # Tratamiento estadístico y filtros de consistencia termodinámica
    df = pd.read_csv(ruta_csv, sep=";", decimal=",").dropna()
    df = df[(df["Pdc"] > 0) & (df["Pac"] > 0)]
    df = df[df["Pac"] < df["Pdc"]]

    p_min = df["Pdc"].min()
    p_max = df["Pdc"].max()
    tensiones_requeridas = [930, 1080, 1200]

    def funcion_costo_global(fronteras_internas):
        limites_completos = np.sort(
            np.concatenate(([p_min], fronteras_internas, [p_max]))
        )
        ssr_total = 0
        for i in range(4):
            mask = (df["Pdc"] >= limites_completos[i]) & (
                df["Pdc"] <= limites_completos[i + 1]
            )
            df_sub = df[mask]

            # Verificación de densidad muestral por cada nivel de tensión nominal
            for v in tensiones_requeridas:
                if len(df_sub[df_sub["Vdc"] == v]) < 5:
                    return 1e12

            _, ssr_tramo = ajustar_tramo_local(df_sub)
            if ssr_tramo == np.inf:
                return 1e12
            ssr_total += ssr_tramo

        return np.sqrt(ssr_total / len(df))

    # Inicialización equidistante del espacio de búsqueda para el optimizador
    fronteras_iniciales = np.linspace(p_min, p_max, 5)[1:-1]

    resultado_global = minimize(
        funcion_costo_global,
        fronteras_iniciales,
        method="Nelder-Mead",
        options={"maxiter": 150, "xatol": 50, "fatol": 0.1},
    )

    fronteras_optimas = np.sort(resultado_global.x)
    limites = np.concatenate(([0], fronteras_optimas, [p_max]))

    sets_parametros = {}
    etiquetas = ["Tramo I", "Tramo II", "Tramo III", "Tramo IV"]

    for i in range(4):
        mask = (df["Pdc"] >= limites[i]) & (df["Pdc"] <= limites[i + 1])
        popt, _ = ajustar_tramo_local(df[mask])
        sets_parametros[etiquetas[i]] = popt

    return limites, sets_parametros, df


# Bloque de ejecución asíncrono para propósitos de verificación local
if __name__ == "__main__":
    print("Ejecutando script en modo diagnóstico individual...")
    limites_test, parametros_test, df_datos = obtener_parametros_optimos_inversor()
    print("\nLímites de tramos optimizados consolidados:")
    print(limites_test)
    print(parametros_test)

    # -------------------------------------------------------------------------
    # BLOQUE DE GRAFICACIÓN: SUPERPOSICIÓN DE CURVAS REALES Y MODELO PIECEWISE
    # -------------------------------------------------------------------------
    plt.figure(figsize=(11, 7))

    # Definición de configuraciones visuales por nivel de tensión nominal
    tensiones_nominales = [930, 1080, 1200]
    colores = {930: "#d95f02", 1080: "#7570b3", 1200: "#1b7c3d"}

    etiquetas_tramos = ["Tramo I", "Tramo II", "Tramo III", "Tramo IV"]

    # 1. Graficar los datos medidos experimentales (Scattering)
    for vdc_n in tensiones_nominales:
        df_v = df_datos[df_datos["Vdc"] == vdc_n]
        plt.scatter(
            df_v["Pdc"],
            df_v["Pac"],
            color=colores[vdc_n],
            alpha=0.4,
            s=15,
            label=f"Datos Medidos ($V_{{dc}} = {vdc_n}\\ V$)",
        )

    # 2. Reconstrucción matemática de la curva continua Piecewise por tramo y tensión
    for vdc_n in tensiones_nominales:
        for i in range(4):
            etiqueta_t = etiquetas_tramos[i]
            popt = parametros_test[etiqueta_t]

            if popt is None:
                continue

            # Definición del dominio local del tramo operativo
            p_inicio = limites_test[i]
            p_fin = limites_test[i + 1]

            # Generación de un vector denso de potencia para suavizado de la curva analítica
            pdc_espacio = np.linspace(p_inicio, p_fin, 200)
            vdc_espacio = np.full_like(pdc_espacio, vdc_n)

            # Evaluación del modelo explícito parametrizado
            pac_modelo = modelo_sandia_explicito((pdc_espacio, vdc_espacio), *popt)

            # Graficar tramo continuo (se incluye etiqueta solo en la primera iteración de tensión)
            lbl = f"Modelo {etiqueta_t}" if vdc_n == tensiones_nominales[0] else ""
            plt.plot(
                pdc_espacio,
                pac_modelo,
                color=colores[vdc_n],
                linestyle="-",
                linewidth=2.5,
                label=lbl,
            )

    # 3. Incorporación de las líneas divisorias de las fronteras óptimas calculadas
    for idx, frontera in enumerate(limites_test[1:-1], start=1):
        plt.axvline(
            x=frontera,
            color="red",
            linestyle="--",
            alpha=0.7,
            linewidth=1.2,
            label="Frontera de Tramo Optimizada" if idx == 1 else "",
        )

    # Ajustes de formato y presentación formal del gráfico
    plt.title(
        "Calibración Dinámica del Modelo Inversor Piecewise-Sandia (NIMBUS)",
        fontsize=13,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Potencia Activa de Entrada DC ($P_{dc}$) [W]", fontsize=11)
    plt.ylabel("Potencia Activa de Salida AC ($P_{ac}$) [W]", fontsize=11)

    # Posicionar la leyenda fuera del gráfico para evitar solapamientos de datos
    plt.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        borderaxespad=0,
        fontsize=9,
        frameon=True,
    )
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()

    # Visualización final del marco analítico
    plt.show()
