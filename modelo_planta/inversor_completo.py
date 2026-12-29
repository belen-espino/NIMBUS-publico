import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas

import numpy as np
import pandas as pd
from config import specs_550
from recurso_solar.modelo_gti import modelar_gti

from equipos.utils.utils_equipos import (
    simular_mpp_modulo_cec,
    evaluar_inversor_vectorial,
    simular_temp_cell,
)

# Diccionario de configuración de la planta

CONFIG_PLANTA = {
    # -----------------------------------------------------------------
    # CENTRO DE TRANSFORMACIÓN 1 (CT1) - Módulos de 555 W
    # -----------------------------------------------------------------
    "1-01": {"n_str": 13, "tipo_modulo": "555", "R_AC": 0.019, "R_DC": 7.52},
    "1-02": {"n_str": 13, "tipo_modulo": "555", "R_AC": 0.016, "R_DC": 12.48},
    "1-03": {"n_str": 13, "tipo_modulo": "555", "R_AC": 0.014, "R_DC": 12.81},
    "1-04": {"n_str": 14, "tipo_modulo": "555", "R_AC": 0.011, "R_DC": 7.95},
    "1-05": {"n_str": 14, "tipo_modulo": "555", "R_AC": 0.008, "R_DC": 13.87},
    "1-06": {"n_str": 13, "tipo_modulo": "555", "R_AC": 0.006, "R_DC": 6.55},
    "1-07": {"n_str": 14, "tipo_modulo": "555", "R_AC": 0.007, "R_DC": 10.82},
    "1-08": {"n_str": 14, "tipo_modulo": "555", "R_AC": 0.008, "R_DC": 14.53},
    "1-09": {"n_str": 14, "tipo_modulo": "555", "R_AC": 0.011, "R_DC": 14.16},
    "1-10": {"n_str": 14, "tipo_modulo": "555", "R_AC": 0.014, "R_DC": 13.87},
    "1-11": {"n_str": 14, "tipo_modulo": "555", "R_AC": 0.016, "R_DC": 7.54},
    "1-12": {"n_str": 14, "tipo_modulo": "555", "R_AC": 0.019, "R_DC": 13.05},
    "1-13": {"n_str": 14, "tipo_modulo": "555", "R_AC": 0.022, "R_DC": 13.05},
    "1-14": {"n_str": 14, "tipo_modulo": "555", "R_AC": 0.021, "R_DC": 14.53},
    "1-15": {"n_str": 13, "tipo_modulo": "555", "R_AC": 0.018, "R_DC": 13.19},
    "1-16": {"n_str": 13, "tipo_modulo": "555", "R_AC": 0.016, "R_DC": 11.67},
    "1-17": {"n_str": 14, "tipo_modulo": "555", "R_AC": 0.014, "R_DC": 13.05},
    "1-18": {"n_str": 13, "tipo_modulo": "555", "R_AC": 0.011, "R_DC": 6.99},
    "1-19": {"n_str": 13, "tipo_modulo": "555", "R_AC": 0.009, "R_DC": 13.88},
    "1-20": {"n_str": 13, "tipo_modulo": "555", "R_AC": 0.006, "R_DC": 11.67},
    "1-21": {"n_str": 13, "tipo_modulo": "555", "R_AC": 0.006, "R_DC": 7.43},
    "1-22": {"n_str": 13, "tipo_modulo": "555", "R_AC": 0.007, "R_DC": 12.81},
    "1-23": {"n_str": 13, "tipo_modulo": "555", "R_AC": 0.010, "R_DC": 6.99},
    "1-24": {"n_str": 13, "tipo_modulo": "555", "R_AC": 0.012, "R_DC": 13.88},
    "1-25": {"n_str": 13, "tipo_modulo": "555", "R_AC": 0.015, "R_DC": 13.88},
    # -----------------------------------------------------------------
    # CENTRO DE TRANSFORMACIÓN 2 (CT2) - Módulos de 550 W
    # -----------------------------------------------------------------
    "2-01": {"n_str": 14, "tipo_modulo": "550", "R_AC": 0.012, "R_DC": 7.45},
    "2-02": {"n_str": 14, "tipo_modulo": "550", "R_AC": 0.009, "R_DC": 7.79},
    "2-03": {"n_str": 14, "tipo_modulo": "550", "R_AC": 0.006, "R_DC": 7.77},
    "2-04": {"n_str": 13, "tipo_modulo": "550", "R_AC": 0.006, "R_DC": 12.81},
    "2-05": {"n_str": 13, "tipo_modulo": "550", "R_AC": 0.009, "R_DC": 6.99},
    "2-06": {"n_str": 13, "tipo_modulo": "550", "R_AC": 0.011, "R_DC": 13.88},
    "2-07": {"n_str": 13, "tipo_modulo": "550", "R_AC": 0.014, "R_DC": 11.66},
    "2-08": {"n_str": 13, "tipo_modulo": "550", "R_AC": 0.014, "R_DC": 7.43},
    "2-09": {"n_str": 13, "tipo_modulo": "550", "R_AC": 0.016, "R_DC": 12.81},
    "2-10": {"n_str": 13, "tipo_modulo": "550", "R_AC": 0.019, "R_DC": 6.99},
    "2-11": {"n_str": 13, "tipo_modulo": "550", "R_AC": 0.021, "R_DC": 13.88},
    "2-12": {"n_str": 13, "tipo_modulo": "550", "R_AC": 0.019, "R_DC": 12.48},
    "2-13": {"n_str": 13, "tipo_modulo": "550", "R_AC": 0.017, "R_DC": 12.81},
    "2-14": {"n_str": 14, "tipo_modulo": "550", "R_AC": 0.014, "R_DC": 14.16},
    "2-15": {"n_str": 14, "tipo_modulo": "550", "R_AC": 0.011, "R_DC": 7.79},
    "2-16": {"n_str": 14, "tipo_modulo": "550", "R_AC": 0.008, "R_DC": 7.54},
    "2-17": {"n_str": 14, "tipo_modulo": "550", "R_AC": 0.006, "R_DC": 13.05},
    "2-18": {"n_str": 13, "tipo_modulo": "550", "R_AC": 0.007, "R_DC": 11.63},
    "2-19": {"n_str": 14, "tipo_modulo": "550", "R_AC": 0.006, "R_DC": 13.44},
    "2-20": {"n_str": 13, "tipo_modulo": "550", "R_AC": 0.006, "R_DC": 11.66},
    "2-21": {"n_str": 13, "tipo_modulo": "550", "R_AC": 0.009, "R_DC": 7.43},
    "2-22": {"n_str": 13, "tipo_modulo": "550", "R_AC": 0.011, "R_DC": 12.81},
    "2-23": {"n_str": 13, "tipo_modulo": "550", "R_AC": 0.014, "R_DC": 6.99},
    "2-24": {"n_str": 14, "tipo_modulo": "550", "R_AC": 0.017, "R_DC": 7.77},
    "2-25": {"n_str": 14, "tipo_modulo": "550", "R_AC": 0.019, "R_DC": 14.52},
}


def calcular_gti(ghi: pd.DataFrame):
    # Calcular GTI a partir de GHI y otros parametros
    print("Calculando GTI")
    return "GTI"


def panel_solar(GTI, temp_air, specs: str = "555"):
    """
    Simula el comportamiento electrotérmico de un módulo fotovoltaico para determinar
    su Punto de Máxima Potencia (MPP) bajo condiciones operativas específicas.

    A partir de la irradiancia global inclinada (GTI) y la temperatura ambiente, la
    función calcula dinámicamente la temperatura de la celda mediante un modelo térmico.
    Posteriormente, evalúa los parámetros eléctricos del módulo según el modelo CEC
    (California Energy Commission) y resuelve de forma iterativa las ecuaciones del
    módulo para hallar el MPP.

    Parámetros
    ----------
    GTI : float o pandas.Series
        Irradiancia Global Total Incidente sobre el plano del arreglo [W/m²].
    temp_air : float o pandas.Series
        Temperatura del aire ambiente [°C].
    specs : str, opcional
        Modelo o potencia nominal del módulo fotovoltaico a simular.
        Por defecto es "550".

    Devuelve
    -------
    mpp : dict o pandas.DataFrame
        Estructura de datos que contiene el conjunto completo de variables operativas
        en el Punto de Máxima Potencia, equivalente a la salida del algoritmo
        `pvlib.pvsystem.max_power_point`.

    Especificación de Variables de Salida y Acceso
    ---------------------------------------------
    La estructura devuelta contiene cinco variables fundamentales del estado
    eléctrico del módulo. El acceso a cada una se realiza mediante la indexación
    de las siguientes claves (keys):

    * ``i_mp`` : float o pandas.Series
        Corriente en el punto de máxima potencia [A].
        Acceso: mpp['i_mp']
    * ``v_mp`` : float o pandas.Series
        Tensión en el punto de máxima potencia [V].
        Acceso: mpp['v_mp']
    * ``p_mp`` : float o pandas.Series
        Potencia máxima de salida del módulo [W]. Es el producto de i_mp y v_mp.
        Acceso: mpp['p_mp']
    * ``i_x`` : float o pandas.Series
        Corriente de paso por el diodo a una tensión intermedia (generalmente 0.5 * Voc).
        Utilizada para la verificación de la forma de la curva I-V.
        Acceso: mpp['i_x']
    * ``i_xx`` : float o pandas.Series
        Corriente de paso por el diodo a una tensión intermedia superior (generalmente 0.5 * (Voc + Vmp)).
        Acceso: mpp['i_xx']

    Consideraciones según el Tipo de Dato de Entrada
    -----------------------------------------------
    El tipo de objeto de la variable `mpp` y la sintaxis avanzada de acceso dependen
    estrictamente de la naturaleza de los datos de entrada (`GTI` y `temp_air`):

    1. Entradas Escalares (Valores puntuales):
       `mpp` se genera como un diccionario estándar. El acceso a una variable específica
       devuelve un único valor numérico (`float`).
       Ejemplo:
       >>> res = panel_solar(GTI=1000, temp_air=25)
       >>> potencia = res['p_mp']

    2. Entradas Vectoriales (Series Temporales / Vectores de NumPy):
       `mpp` se genera como un objeto `pandas.DataFrame`. Las claves se convierten en
       columnas de la matriz. Se habilita el acceso indexado tradicional o el acceso
       por atributos de objeto.
       Ejemplo:
       >>> res = panel_solar(GTI=serie_gti, temp_air=serie_temp)
       >>> corriente_mpp = res['i_mp']  # Indexación por clave
       >>> tension_mpp = res.v_mp       # Acceso por atributo
    """
    # Calcular parámetros dinámicos del panel según temperatura
    temp_cell = simular_temp_cell(GTI, temp_air, tipo_modulo="555")

    # Calcula MPP utilizando el modelo de un solo diodo (CEC) mediante el método de Newton
    mpp = simular_mpp_modulo_cec(GTI, temp_cell, specs)

    # print("Panel solar funcionando")
    return mpp


def inversor(
    gti_serie: pd.Series, temp_air_serie: pd.Series, etiqueta: str
) -> pd.Series:
    """
    Simula el comportamiento energético de un único inversor específico a partir
    de su etiqueta, extrayendo sus parámetros de diseño del diccionario global.

    Parámetros
    ----------
    gti_serie : pandas.Series
        Serie temporal de Irradiancia Global Inclinada [W/m²].
    temp_air_serie : pandas.Series
        Serie temporal de Temperatura Ambiente [°C].
    etiqueta : str
        Identificador único del inversor a simular (ej. "1-01", "2-01").

    Devuelve
    -------
    pac_inv : pandas.Series

        Serie temporal con la potencia activa AC [W] calculada para el inversor.
    """
    FP = 0.8
    # Verificación de existencia de la etiqueta en la base de datos de la planta
    if etiqueta not in CONFIG_PLANTA:
        raise KeyError(
            f"La etiqueta de inversor '{etiqueta}' no se encuentra en CONFIG_PLANTA."
        )
    # Acceso al diccionario global empleando la etiqueta dada como entrada
    parametros = CONFIG_PLANTA[etiqueta]
    # Desempaquetado de las tres columnas de datos específicos del equipo
    n_str = parametros["n_str"]
    tipo_modulo = parametros["tipo_modulo"]
    resistencia_dc = parametros["R_DC"]
    resistencia_ac = parametros["R_AC"]
    # 1. Simulación térmica y eléctrica del módulo fotovoltaico asignado
    res_panel = panel_solar(GTI=gti_serie, temp_air=temp_air_serie, specs=tipo_modulo)
    # 2. Extracción de variables en el Punto de Máxima Potencia (MPP)
    pdc_modulo = res_panel["p_mp"]
    vdc_modulo = res_panel["v_mp"]
    idc_modulo = res_panel["i_mp"]
    # 3. Escalamiento eléctrico según la topología del string (36 módulos en serie)
    vdc_sistema = vdc_modulo * 36
    pdc_sistema_bruta = pdc_modulo * 36 * n_str
    # 4. Cálculo analítico de pérdidas por efecto Joule en las líneas DC
    # perdidas_dc = (idc_modulo**2) * R_cable * n_str
    perdidas_dc = (idc_modulo**2) * resistencia_dc
    # Potencia neta depurada que ingresa al inversor
    pdc_sistema_neta = pdc_sistema_bruta - perdidas_dc
    # 5. Conversión estática de potencia de continua a alterna (Modelo Sandia)
    pac_inv = evaluar_inversor_vectorial(pdc_sistema_neta, vdc_sistema)
    pac_inv.loc[gti_serie.isna()] = np.nan
    # 6. Cálculo analítico de pérdidas por efecto Joule en las líneas AC
    # iac_inv = pac_inv / (np.sqrt(3) * 800 * FP)
    iac_inv = pac_inv / (np.sqrt(3) * 800)
    perdidas_ac = 3 * (iac_inv**2) * resistencia_ac
    # 7. Potencia desde cada inv en el CT correspondiente
    pac_inv_CT = (
        pac_inv - perdidas_ac
    )  # Se puede poner como salida de la función: pac_inv, pac_inv_CT
    # 8. Pérdidas por eficiencia del inversor
    perdidas_inv = pdc_sistema_neta - pac_inv
    # Topeo salida del inversor en 200kW
    pac_inv_CT = pac_inv_CT.clip(upper=200000)
    # print("Inversor funcionando")
    return pac_inv_CT, pdc_sistema_neta, pac_inv, perdidas_dc, perdidas_ac
