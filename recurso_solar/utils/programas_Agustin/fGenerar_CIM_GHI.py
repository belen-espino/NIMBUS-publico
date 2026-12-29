# Agustin Laguarda 20/07/2020
# entrenear a y b en las estaciones les, zue, tai y arm

# similar a main_generar_entrenar_CIM-GHI
# pero en formato funciona

from fGenerar_F0 import fGenerar_F0
from diccionarios import *
import modelos_cielo_claro as mcc
import variables_solares as vs
import sys
import pvlib as pv
import pandas as pd
import numpy as np
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
sys.path.append('./FunPy_202005/')

# locaciones de plantas PV: PXX  XX en [01,17]
# estaciones rmcis (validacion)  ['les', 'zue', 'arm', 'tai']
# paso : paso temporal (recomendado 15 mins 2018)


def fGenerar_CIM_de_FR(T, FR, paso, CelSize, est):
    # Io=1361
    zo = 8434.5  # msnm.
    # paso= 15    #minutal
    cod_paso = 'e'+str(paso)
    Rmax = 85
    #CelSize = 'C125x125'
    # a=0.867 les
    # b=0.102
    # promedios
    a = 0.855  # calculados en /modulo_CIM/resultados_training y
    b = 0.111

    CODest = dEST[est][0]
    LATdeg = dEST[est][1]
    LONdeg = dEST[est][2]
    alt = dEST[est][3]
    if np.isnan(alt):
        alt = 50
    print('Buscar la altura correcta de '+est)

    LATrad = LATdeg*np.pi/180
    pcoef = np.exp(-alt/zo)

    # importo datos sat
    #RUTA = '../202004_satellite_processing'
    #RUTAfr = '{}/{}/{}/{}/{}_{}{}_{}{}'.format(RUTA, 'datos', est, 'sat', est, 'FR', cod_paso, str(YEA), '.csv')

    #############################################################################
    #    1 - CANTIDADES UTILES
    #############################################################################
    # ANGULOS SOLARES
    ANGS = pv.solarposition.get_solarposition(
        T+pd.Timedelta(str(paso/2)+'min'), LATdeg, LONdeg)  # altLOC[j]
    ANGS.index = T  # etiqueta al inicio de la hora
    ZEdeg = ANGS.zenith
    CZEho = np.cos(ZEdeg*np.pi/180)

    [CZEh2, Fn, _, _, _, _] = vs.calcular_variables_solares(
        LATdeg, LONdeg, T.dayofyear, T.hour, T.minute+paso/2, T.year, 0)
    Pcoef = Fn*0+pcoef

    #m = pv.atmosphere.relativeairmass(ANGS.zenith, model='young1994')
    #kt = GHI/(Io*Fn*CZEho)

    #############################################################################
    # Calculo modelo de cielo claro
    #############################################################################
    # importo ciclos TL
    CY_TLesl = pd.read_csv('./cicos_TL/TL_ciclo_unico',
                           index_col=0)  # ciclo regional
    # -- series de -TL interpoladoa linealmente
    doy_medio = [15, 45, 75, 105, 136, 166, 197, 228,
                 258, 289, 319, 350]  # doy del centro de cada mes
    TL = np.interp(T.dayofyear, doy_medio, CY_TLesl.iloc[:, 0], period=366)
    [ESR, _, _] = mcc.ESRA(CZEho, Fn, TL, Pcoef)

    #############################################################################
    # Calculo el brillo de fondo
    #############################################################################
    # importo parametros calculo brillo de fondo
    RUTA_parf0 = '{}/{}/{}_parametros_{}{}_{}{}'.format(
        './resultados_brillo_fondo', est, est, 'F0', cod_paso, '2018', '.csv')
    # el 2018 es por el periodo de entrenamiento de los parametros
    PARf0 = pd.read_csv(RUTA_parf0, index_col=0)
    [F0, _, _, _] = fGenerar_F0(T, PARf0[CelSize], LATdeg, LONdeg, paso)

    #############################################################################
    # Calculo indice de nubosidad
    #############################################################################
    Rp = FR/CZEho
    R0 = F0/CZEho
    R0[R0 > 16] = 16

    NUB = (Rp - R0)/(Rmax-R0)
    dC = 0.05
    NUB[NUB > 1+dC] = 1+dC
    NUB[NUB < -dC] = -dC

    GHI = ESR*(a*(1-NUB)+b)

    return GHI, CZEho, ESR, NUB, F0
