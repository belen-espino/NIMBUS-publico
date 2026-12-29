import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import os


# =========================================================
# IMPORTACIÓN DE MÓDULOS DE LA RAÍZ Y DEPENDENCIAS
# =========================================================
import config as config


import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from pvlib import inverter, temperature, ivtools, pvsystem

# =========================================================
# =========================================================
# MODELO DEL INVERSOR  ENTRADA=(pdc, vdc)
# =========================================================
# =========================================================

# Inyección dinámica de dependencias desde el paquete de calibración del inversor
from equipos.utils.utils_param_inv import obtener_parametros_optimos_inversor

# =============================================================================
# PARAMETRIZACIÓN ESTÁTICA UNIFICADA: INVERSOR DE POTENCIA (SANDIA PIECEWISE)
# =============================================================================
# Se invoca la función del motor de optimización matemática de forma única al importar
LIMITES_INV, SETS_PARAMETROS_INV = obtener_parametros_optimos_inversor()
ETIQUETAS_INV = ["Tramo I", "Tramo II", "Tramo III", "Tramo IV"]


# =========================================================
# FUNCIÓN DE EVALUACIÓN CONDICIONAL (INFERENCIA ESCALAR)
# =========================================================
def evaluar_inversor_escalar(pdc, vdc):
    """
    Selecciona el set de parámetros de Sandia correspondiente según el rango de
    potencia continua de entrada y ejecuta la simulación para un punto instantáneo.
    """
    print("pdc", pdc)
    print("vdc", vdc)
    # Restricción física de apagado o inyección inversa
    if pdc <= 0:
        return 0.0

    # Búsqueda del tramo operativo correspondiente
    for i in range(4):
        if pdc <= LIMITES_INV[i + 1]:
            popt = SETS_PARAMETROS_INV[ETIQUETAS_INV[i]]
            params = {
                "Paco": config.P_ac_nominal_inv,
                "Pdco": popt[4],
                "Vdco": config.V_dco_inv,
                "Pso": config.P_so_inv,
                "Pnt": config.P_nt_inv,
                "C0": popt[0],
                "C1": popt[1],
                "C2": popt[2],
                "C3": popt[3],
            }
            return float(inverter.sandia(vdc, pdc, params))

    # Resguardo asintótico para valores que excedan la frontera superior de control
    popt_abs = SETS_PARAMETROS_INV[ETIQUETAS_INV[-1]]
    params_abs = {
        "Paco": config.P_ac_nominal_inv,
        "Pdco": popt_abs[4],
        "Vdco": config.V_dco_inv,
        "Pso": config.P_so_inv,
        "Pnt": config.P_nt_inv,
        "C0": popt_abs[0],
        "C1": popt_abs[1],
        "C2": popt_abs[2],
        "C3": popt_abs[3],
    }
    return float(inverter.sandia(vdc, pdc, params_abs))


def evaluar_inversor_vectorial(pdc, vdc):
    """
    Evalúa de forma vectorial el modelo de Sandia para un inversor,
    gestionando las restricciones físicas mediante máscaras booleanas.
    """
    # Inicialización del vector de potencia de salida en corriente alterna (Pac)
    pac_inv = pd.Series(0.0, index=pdc.index)

    # Condición de operación: potencia de entrada positiva y valores no nulos
    condicion_operativa = (pdc > 0) & (pdc.notna()) & (vdc.notna())

    # Filtrado de datos operativos
    pdc_filtrado = pdc[condicion_operativa]
    vdc_filtrado = vdc[condicion_operativa]

    # Evaluación por tramos según los límites del inversor
    for i in range(4):
        limite_inferior = LIMITES_INV[i]
        limite_superior = LIMITES_INV[i + 1]

        # Máscara para el tramo actual
        en_tramo = (pdc_filtrado > limite_inferior) & (pdc_filtrado <= limite_superior)

        if en_tramo.any():
            popt = SETS_PARAMETROS_INV[ETIQUETAS_INV[i]]
            params = {
                "Paco": config.P_ac_nominal_inv,
                "Pdco": popt[4],
                "Vdco": config.V_dco_inv,
                "Pso": config.P_so_inv,
                "Pnt": config.P_nt_inv,
                "C0": popt[0],
                "C1": popt[1],
                "C2": popt[2],
                "C3": popt[3],
            }

            # Cálculo empleando el modelo de Sandia sobre los arreglos filtrados
            resultado = inverter.sandia(
                vdc_filtrado[en_tramo], pdc_filtrado[en_tramo], params
            )
            pac_inv.loc[en_tramo[en_tramo].index] = resultado

    # =============================================================================
    # INCORPORACIÓN: RESGUARDO ASINTÓTICO PARA EXCESO DE FRONTERA SUPERIOR
    # =============================================================================
    limite_maximo_control = LIMITES_INV[4]
    en_exceso = pdc_filtrado > limite_maximo_control

    if en_exceso.any():
        popt_abs = SETS_PARAMETROS_INV[ETIQUETAS_INV[-1]]
        params_abs = {
            "Paco": config.P_ac_nominal_inv,
            "Pdco": popt_abs[4],
            "Vdco": config.V_dco_inv,
            "Pso": config.P_so_inv,
            "Pnt": config.P_nt_inv,
            "C0": popt_abs[0],
            "C1": popt_abs[1],
            "C2": popt_abs[2],
            "C3": popt_abs[3],
        }

        # Cálculo matemático con el set de parámetros asintóticos de resguardo
        resultado_abs = inverter.sandia(
            vdc_filtrado[en_exceso], pdc_filtrado[en_exceso], params_abs
        )
        pac_inv.loc[en_exceso[en_exceso].index] = resultado_abs

    return pac_inv


# =========================================================
# OPERADOR MATRICIAL VECTORIZADO PARA SERIES TEMPORALES
# =========================================================
# Función para llamar desde otros scripts pasándole vectores de Pandas o NumPy
simular_inversor_nimbus = np.vectorize(evaluar_inversor_escalar)


# =========================================================
# =========================================================
# MODELO DEL MODULO  ENTRADA=(poa_irrad, temp_cell)
# =========================================================
# =========================================================

# =========================================================
# AJUSTE DE PARÁMETROS REFERENCIA CEC (Se ejecuta al importar)
# =========================================================
PARAMETROS_MODULOS = {}

for clave_modulo, specs in [("555", config.specs_555), ("550", config.specs_550)]:
    I_L_ref, I_o_ref, R_s, R_sh_ref, a_ref, Adjust = ivtools.sdm.fit_cec_sam(
        celltype=specs["celltype"],
        v_mp=specs["v_mp"],
        i_mp=specs["i_mp"],
        v_oc=specs["v_oc"],
        i_sc=specs["i_sc"],
        alpha_sc=specs["alpha_sc"],
        beta_voc=specs["beta_voc"],
        gamma_pmp=specs["gamma_pmp"],
        cells_in_series=specs["cells_in_series"],
        temp_ref=specs["temp_ref"],
    )
    PARAMETROS_MODULOS[clave_modulo] = {
        "alpha_sc": specs["alpha_sc"],
        "a_ref": a_ref,
        "I_L_ref": I_L_ref,
        "I_o_ref": I_o_ref,
        "R_sh_ref": R_sh_ref,
        "R_s": R_s,
        "Adjust": Adjust,
        "eficiencia": specs["eficiencia"],
    }


def simular_temp_cell(GTI, temp_air, tipo_modulo="555"):
    p = PARAMETROS_MODULOS[tipo_modulo]
    return temperature.pvsyst_cell(
        poa_global=GTI, temp_air=temp_air, module_efficiency=p["eficiencia"] / 100
    )


def simular_mpp_modulo_cec(poa_irrad, temp_cell, tipo_modulo="555"):
    """
    Simula el comportamiento eléctrico del punto de máxima potencia (MPP)
    de un módulo fotovoltaico individual bajo el modelo estadístico CEC.

    Parámetros:
    -----------
    poa_irrad : pandas.Series o numpy.ndarray
        Irradiancia efectiva en el plano del módulo (POA) [W/m²].
    temp_cell : pandas.Series o numpy.ndarray
        Temperatura de la celda fotovoltaica [ºC].

    Retorna:
    --------
    results : OrderedDict
        Diccionario de Pandas Series con las variables de operación del MPP:
        'v_mp' (V), 'i_mp' (A), 'p_mp' (W), 'v_oc' (V), 'i_sc' (A).
    """
    if tipo_modulo not in PARAMETROS_MODULOS:
        raise ValueError(f"Tipo de módulo '{tipo_modulo}' no parametrizado.")

    p = PARAMETROS_MODULOS[tipo_modulo]

    # poa_limpia = (
    #    poa_irrad.clip(lower=0) if hasattr(poa_irrad, "clip") else max(poa_irrad, 0)
    # )

    params = pvsystem.calcparams_cec(
        effective_irradiance=poa_irrad,
        temp_cell=temp_cell,
        alpha_sc=p["alpha_sc"],
        a_ref=p["a_ref"],
        I_L_ref=p["I_L_ref"],
        I_o_ref=p["I_o_ref"],
        R_sh_ref=p["R_sh_ref"],
        R_s=p["R_s"],
        Adjust=p["Adjust"],
    )
    return pvsystem.max_power_point(*params, method="newton")
