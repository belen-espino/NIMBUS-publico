#---Agusti­n Laguarda 1/09/2023
#---levantar archovos binarios de FR

import numpy as np
import pandas as pd
import sys
import pylab as plt
from fGenerar_F0 import fGenerar_F0  

#########################################
# Datos para Salta unicamente:
cod = 'sla'
A = 0.876319395924449
B = 10.8700512358944
C = 0.372582945570148
D = 0.4663014811349

PAR = [A,B,C,D] 

LATdeg = -24.728611
LONdeg = -65.40944
alt = 1233 #msnm

########################################

yea = '2023'

arch= 'sla_C125x125_'+yea

fr_file  = arch +'.FR'
cnt_file = arch +'.CNT'
msk_file = arch +'.MSK'
date_file= arch +'.DATE'

fid = open(fr_file, 'r')
FR = np.fromfile(fid, dtype='float32')
fid.close()

fid = open(cnt_file, 'r')
CNT = np.fromfile(fid, dtype='int16')
fid.close()

fid = open(msk_file, 'r')
MSK = np.fromfile(fid, dtype='int16')
fid.close()

fid = open(date_file, 'r')
DATE = np.fromfile(fid, dtype='float32')
fid.close()

date_reshaped = np.reshape(DATE,(int(len(DATE)/6),6))

YEA = date_reshaped[:,0] #año
DOY = date_reshaped[:,1] # dia corrido del año
HRA = date_reshaped[:,2] #hora
MIN = date_reshaped[:,3] # minuto

Fecha_df = pd.DataFrame({'year':YEA, 'day_of_year':DOY, 'hour':HRA, 'minutes':MIN},dtype=int)
Fecha_str = Fecha_df['year'].astype(str) + '-' + Fecha_df['day_of_year'].astype(str)+' '+Fecha_df['hour'].astype(str)+':'+Fecha_df['minutes'].astype(str)
T = pd.DatetimeIndex(pd.to_datetime(Fecha_str, format='%Y-%j %H:%M'))
date_dict = {}

#############################################################################
# genero el factor de reflectancia de fondo
#############################################################################
[F0, CZEho,_,_] = fGenerar_F0(T, PAR, LATdeg, LONdeg, 10)

#############################################################################
# Calculo indice de nubosidad
#############################################################################
Rmax = 85
Rp = FR/CZEho
R0 = F0/CZEho
R0[R0>16] = 16
    
NUB1 = (Rp - R0)/(Rmax-R0)
NUB1[NUB1>1] = 1
NUB1[NUB1<0] = 0

NUB2 = (Rp - R0)/(Rmax-R0)
dC = 0.05
NUB2[NUB2>1+dC] = 1+dC
NUB2[NUB2<-dC] =-dC

DATout=pd.DataFrame(index=T, columns=['CSZ','FR','FR0','C1','C2','MSK'])
DATout['CSZ'] =CZEho
DATout['FR']  =FR
DATout['FR0'] =F0
DATout['C1']   =NUB1
DATout['C2']   =NUB2
DATout['MSK'] =MSK

DATout.to_csv('depurado_'+arch+'.csv')









