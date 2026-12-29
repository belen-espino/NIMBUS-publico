# Agustin Laguarda 20/07/2020
# genera brillo de fondo a partir de parametros ya entrenados

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import numpy as np
import pandas as pd
import pvlib as pv
import sys
sys.path.append('./FunPy_202005/')
#from diccionarios import *

def fGenerar_F0(T, PAR, LATdeg, LONdeg, paso):
    """
        T: fecha
        PAR: Parametros
        LATdeg: Latitud en grados
        LONdeg: Logitud en grados
        paso: minutos entre muestra y muestra
    """
    LONdeg_sat = -75
    
    LATrad = LATdeg*np.pi/180
    #    1 - CANTIDADES UTILES
    # ANGULOS SOLARES
    ANGS = pv.solarposition.get_solarposition(T+pd.Timedelta( str(paso/2)+'min'), LATdeg, LONdeg)#altLOC[j]
    ANGS.index=T #etiqueta al inicio de la hora
    ZEdeg = ANGS.zenith
    CZEho = np.cos(ZEdeg*np.pi/180)
    SZEho = np.sqrt( 1 - CZEho*CZEho) # seno del angulo cenital
    # Nomenclatura:
    # d -deg, r-dad
    # C/S -> seno o coseno
    # AS -> altura solar
    # AZ -> azimut
    # ZE  -> zenital angle
    # h- Helios (sol)
    # o- Observador
    # s- Satelite
    AShod = np.array(ANGS.elevation)
    AZhod = np.array(ANGS.azimuth)
    if np.sign(LATdeg) > 0:
        AZhod = AZhod - 180
    else:
        AZhod[AZhod>180] = AZhod[AZhod>180] - 360
        AZhod = -AZhod
    
    CAZho = np.cos(np.pi * AZhod / 180) # coseno del azimut
  
    CMC = (CZEho > 0)
    CZEho[~CMC] = 0
    SZEho[~CMC] = 0
    AZhod[~CMC] = 0
    AShod[~CMC] = 0
    CAZho[~CMC] = 0
    
    # ANGULOS SATELITE
    
    WRsor = (np.pi / 180) * (LONdeg - LONdeg_sat);
   
    AZsor = np.arctan(np.tan(WRsor) / np.sin(np.abs(LATrad))) # el menos es para que de positivo
  
    AZshr = np.pi * AZhod / 180 - AZsor
    AZshr[~CMC] = 0
    CAZsh = np.cos(AZshr)
    CAZsh[~CMC] = 0

    #############################################################################
    # Calculo el brillo de fondo 
    #############################################################################
    #importo parametros calculo brillo de fondo
    [A,B,C,D] = PAR 
    F0 = A + B*CZEho + C* SZEho*CAZsh + D* SZEho*CAZsh*CAZsh 
    F0[CZEho<=0]=0 
    
    return F0, CZEho, SZEho, CAZsh
