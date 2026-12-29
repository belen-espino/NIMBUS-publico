import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

# =============================================================================
# NIMBUS PROJECT - DEPARTAMENTO DE ENERGÍA SOLAR
# ARCHIVO: Modelado_Equipos/utils/utils_param_inv.py
# LÓGICA DE CALIBRACIÓN DINÁMICA DEL MODELO DE INVERSOR PIECEWISE-SANDIA
# =============================================================================

import os
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize

import config

# Parámetros fijos de diseño obtenidos de la hoja de especificaciones técnicas
PACO = config.P_ac_nominal_inv  # Potencia máxima de salida AC nominal [W]
VDCO = config.V_dco_inv  # Tensión de referencia de entrada DC [V]
PSO = config.P_so_inv  # Potencia de pérdidas parásitas en el arranque [W]

# Fijación analítica de PDCO basada en la eficiencia máxima del inversor (99.0%)
PDCO = PACO / 0.990  # Aprox. 217171.72 W para PACO = 215000 W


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

    return limites, sets_parametros


# Bloque de ejecución asíncrono para propósitos de verificación local
if __name__ == "__main__":
    print("Ejecutando script en modo diagnóstico individual...")
    limites_test, parametros_test = obtener_parametros_optimos_inversor()
    print("\nLímites de tramos optimizados consolidados:")
    print(limites_test)
    print(parametros_test)
