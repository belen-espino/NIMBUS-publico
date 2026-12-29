# Agustin Laguarda 16/07/2020
# entrenear a y b en las estaciones les, zue, tai y arm

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import numpy as np
import pandas as pd
import pylab as plt
import pvlib as pv
import sys
sys.path.append('./FunPy_202005/')
import cargar_RMCIS_CSV as cargar
#import cargar_PX_MERRA as cmerra
import variables_solares as vs
import fCalculo_indicadores as ind
import modelos_cielo_claro as mcc
#import Generar_bandera_hora_clara as ccdet
#import TL_de_var_atm
import time as t
from termcolor import colored
from diccionarios import *
##import datetime
#from sklearn.linear_model import LinearRegression
from scipy.optimize import curve_fit
from CIM_aux import modelo_CIM
import filtro_QC_BSRN as BSRN

tiempo_i=t.time() # tiempo inicial
Io=1361
zo = 8434.5 # msnm.
paso= 15    #minutal
cod_paso = 'e'+str(paso)
YEA=2018

Rmax = 85
CelSize = 'C125x125'

#          0      1     2      3      4      5      6     7       8  
COD_SAT = ['les','sai','rcl', 'tti', 'azt', 'lbi', 'zue', 'arm', 'tai'] #COD_SAT = ['P01','P02','P03','P04','P05','P06','P07','P08','P09','P10','P11','P12','P13','P14','P15','P16','P17']
# solo 0,6,7,8
j=0 #defino estacion

est=COD_SAT[j]
CODest = dEST[est][0]
LATdeg = dEST[est][1]
LONdeg = dEST[est][2]
alt = dEST[est][3]
   
LATrad = LATdeg*np.pi/180
pcoef =  np.exp(-alt/zo)
    
# importo datos sat
    
RUTA = '../202004_satellite_processing'

RUTAfr = '{}/{}/{}/{}/{}_{}{}_{}{}'.format(RUTA, 'datos', est, 'sat', est, 'FR', cod_paso, str(YEA), '.csv')
    
SAT = pd.read_csv(RUTAfr, header=None, dtype=np.float64)
df = pd.DataFrame({'year': SAT[0],  'month': SAT[2], 'day':SAT[3], 'hour':SAT[4], 'minute':SAT[5]})
T = pd.DatetimeIndex(pd.to_datetime(df))
SAT.index=T

RUTAdatos='{}/{}/{}/{}/{}_{}{}_{}{}'.format(RUTA, 'datos', est, 'solar', est, 'GHI', cod_paso, str(YEA), '.csv')
DAT = pd.read_csv(RUTAdatos, header=None, dtype=np.float64)
GHI = DAT[7]
GHI.index=T
#############################################################################
#    1 - CANTIDADES UTILES
#############################################################################
# ANGULOS SOLARES
ANGS = pv.solarposition.get_solarposition( T+pd.Timedelta( str(paso/2)+'min'), LATdeg, LONdeg)#altLOC[j]
ANGS.index=T #etiqueta al inicio de la hora
ZEdeg = ANGS.zenith
CZEho = np.cos(ZEdeg*np.pi/180)
#CSZ[CSZ<0]=0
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
[CZEh2, Fn, DELTArad, Wrad, EcTmin, AZrad] = vs.calcular_variables_solares(LATdeg, LONdeg, T.dayofyear, T.hour, T.minute+paso/2, T.year, 0)
Pcoef =  Fn*0+pcoef
if np.isnan(alt): alt=50 
print('Buscar la altura correcta')

AShod = np.array(ANGS.elevation)
AZhod = np.array(ANGS.azimuth)
if np.sign(LATdeg) > 0:
    AZhod = AZhod - 180
else:
    AZhod[AZhod>180] = AZhod[AZhod>180] - 360
    AZhod = -AZhod
    
CAZho = np.cos(np.pi * AZhod / 180) # coseno del azimut
SAZho = np.sin(np.pi * AZhod / 180) # coseno del azimut
  
CMC = (CZEho > 0)
CZEho[~CMC] = 0
SZEho[~CMC] = 0
AZhod[~CMC] = 0
AShod[~CMC] = 0
CAZho[~CMC] = 0
    
# ANGULOS SATELITE
LONdeg_sat = -75
WRsor = (np.pi / 180) * (LONdeg - LONdeg_sat);
   
AZsor = np.arctan(np.tan(WRsor) / np.sin(np.abs(LATrad))) # el menos es para que de positivo
  
AZshr = np.pi * AZhod / 180 - AZsor
AZshr[~CMC] = 0
CAZsh = np.cos(AZshr)
CAZsh[~CMC] = 0

m = pv.atmosphere.relativeairmass(ANGS.zenith, model='young1994')
kt = GHI/(Io*Fn*CZEho)

#############################################################################
# Calculo modelo de cielo claro
#############################################################################
#importo ciclos TL
CY_TLesl = pd.read_csv('./cicos_TL/TL_ciclo_unico', index_col = 0) #ciclo regional 
#-- series de -TL interpoladoa linealmente
doy_medio = [15, 45, 75, 105, 136, 166, 197, 228, 258, 289, 319, 350] #doy del centro de cada mes
TL = np.interp(T.dayofyear, doy_medio, CY_TLesl.iloc[:,0], period = 366)
[ESR,_,_] = mcc.ESRA(CZEho, Fn, TL, Pcoef)

#############################################################################
# Calculo el brillo de fondo 
#############################################################################

FR = SAT[rSAT.index(CelSize)+7]
#importo parametros calculo brillo de fondo
RUTA_parf0 = '{}/{}/{}_parametros_{}{}_{}{}'.format('./resultados_brillo_fondo',est, est, 'F0', cod_paso,str(YEA), '.csv')
PARf0 = pd.read_csv(RUTA_parf0, index_col=0)
[A,B,C,D] = PARf0[CelSize] 
F0 = A + B*CZEho + C* SZEho*CAZsh + D* SZEho*CAZsh*CAZsh 
F0[CZEho<=0]=0 
#############################################################################
# Calculo indice de nubosidad
#############################################################################
Rp = FR/CZEho
R0 = F0/CZEho
R0[R0>16] = 16
    
NUB = (Rp - R0)/(Rmax-R0)
dC = 0.05
NUB[NUB>1+dC] = 1+dC
NUB[NUB<-dC] =-dC
       
###########################################################################
#   Mascaras de calidad a los datos de GHI
###########################################################################
ktp = kt/ (1.031*np.exp(-1.4/(0.9 + 9.4/m))+0.1)
ktp_max = 0.87
[ESRA_QC,_,_] = mcc.ESRA(np.array(CZEho), Fn, Fn*0+1.8, Pcoef)# 
ESRA_QC = pd.Series(ESRA_QC, index = T)
            
msk_QC_esra = (GHI < ESRA_QC) & (GHI > 1) 
msk_QC_bsrn = BSRN.filtro_BSRN_GHI_er(Io*Fn, CZEho, GHI)
msk_QC_cos  = CZEho > 0.12
msk_QC_ktp  = (ktp < ktp_max) & (ktp >0) 
msk_nan = (pd.isna(ESR)==False) & (pd.isna(GHI)==False) & (pd.isna(NUB)==False) 
            
msk_QC = msk_QC_esra & msk_QC_bsrn & msk_QC_cos & msk_QC_ktp & msk_nan
       
#############################################################################
# ajusto parametros y hallo indicadores
#############################################################################
# ajuste NO lineal entre GHI y GHIcc (a(1-N) + b)
def func_aux(GHIcs, *PAR): return modelo_CIM(GHIcs, NUB[msk_QC], *PAR)
# ESRA
[PARcim,_] = curve_fit(func_aux, ESR[msk_QC], GHI[msk_QC], p0=[0.9,0.1])
CIM = func_aux(ESR, *PARcim)
MET = ind.todas_las_metricas(CIM[msk_QC], GHI[msk_QC])

MET.to_csv('./resultados_training/METRICAS_'+est+'_'+CelSize+'.csv')
np.savetxt('./resultados_training/AyB_'+est+'_'+CelSize+'.csv',PARcim)

#############################################################################
#    Graficas
#############################################################################
LS = 18
FIG=plt.figure(figsize=(8, 8))
[H,x,y]=np.histogram2d(GHI[msk_QC], CIM[msk_QC], bins=100, range=[[0,1200],[0,1200]])
H[H==0]=np.nan#para que quede blanco donde no hay puntos
plt.grid(linestyle='-', linewidth=1, color='lightgray')
plt.imshow(np.transpose(H), interpolation='nearest', origin='low',extent=[x[0], x[-1], y[0], y[-1]],vmin=0, vmax=50)
#plt.colorbar()
plt.title('estacion : '+est)
plt.plot([0,1200], [0,1200],'k-')
plt.xlabel('GHI medidas en tierra ($Wh/m^2$)',fontsize=LS-2)
plt.ylabel('modelo CIM ($Wh/m^2$)', fontsize=LS-2)
plt.show()
plt.tick_params(labelsize=LS)
plt.tight_layout()
tx=' MBD  = '+str(round(MET['MBD'],2))+r'$W/m^2$ rMBD = '+str(round(MET['rMBD']*100,1))\
    +'% \n RMSD = '+ str(round(MET['RMS'],1))+r'$W/m^2$ rRMSD = '+str(round(MET['rRMS']*100,1))+' %'\
    +'\n MAD  = '+str(round(MET['MAD'],2))+r'$W/m^2$ rMAD = '+str(round(MET['rMAD']*100,1))\
    +'% \n corr  = '+str(round(MET['corr'],3))+ ' ND = '+ str(int(MET['N']))\
    +'\n a = '+str(round(PARcim[0],3)) + ' b = '+str(round(PARcim[1],3))
ax=plt.subplot(1,1,1)
ax.text(10,1200*0.8,tx, fontsize=LS-4, bbox=dict(facecolor='white', alpha=1, edgecolor = 'lightgray'))
plt.savefig('./resultados_training/scatter_CIM_'+est+'_'+CelSize+'.png')

##RUTAfig = "{}/{}/{}_{}{}_{}_{}{}".format('./resultados_brillo_fondo', est,est,'F0', cod_paso,rSAT[celda], str(YEA), '.png')
##plt.savefig(RUTAfig)
##print(est+'--'+rSAT[celda]+' ::: Parametros finales :: A: '+str(round(A,3))+' B: '+str(round(B,3))+ 'C: '+str(round(C,3))+' D: '+str(round(D,3)))
    
tiempo_f=t.time() # tiempo inicial
print('tiempo total del script: '+str(round(tiempo_f-tiempo_i,0))+' segs.')

