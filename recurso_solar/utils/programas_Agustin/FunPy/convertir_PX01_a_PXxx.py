import os
import calendar
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lib_LES import *
from diccionarios import *

###############################################################################

# PARAMS
RUTAori = './'#'/rolo/workspace/WSolar/papers/202004_spatial_smoothing/'

# ESPECIFICACION ENTRADA
CODsat = 'tai'
CODprd = 'GHI'
YEA = 2018

# ESPECIFICACION SALIDA
paso = 15;

###############################################################################

# BASIC INIT
os.chdir(RUTAori)

# INIT SALIDA
CODsal = 'e'+str(paso)
FRQsal = str(paso)+'min'

# SW INIT
CODmed = dEST[CODsat][0]
LATdeg = dEST[CODsat][1]
LONdeg = dEST[CODsat][2]
z = dEST[CODsat][3]
print('SAT = ' + str(CODsat) + ' :: MED = ' + str(CODmed) + ' :: LAT = {:2.4f}'.format(LATdeg) + ' :: LON = {:2.4f}'.format(LONdeg) + ' :: z = {:3.0f}m'.format(z))

# VECTORES TEMPORALES MINUTALES
TMPe01 = pd.date_range(str(YEA)+'-01-01', str(YEA+1)+'-01-01', closed='left', freq='1min', tz=0)
TMPexx = pd.date_range(str(YEA)+'-01-01', str(YEA+1)+'-01-01', closed='left', freq=FRQsal, tz=0)
IDTexx = pd.date_range(str(YEA)+'-01-01', str(YEA+1)+'-01-01', closed='left', freq=FRQsal, tz=0) + pd.Timedelta(str(paso/2)+'min')
DELTArad_exx, EOTmin_exx, Fn_exx, _ = calculo_solar_diario(np.array(IDTexx.year, dtype='int64'), np.array(IDTexx.dayofyear, dtype='int64'))
COZexx, CMCexx, _, _ = calculo_solar_INS(LATdeg, LONdeg, DELTArad_exx, EOTmin_exx, np.array(IDTexx.hour, dtype='int64'), np.array(IDTexx.minute, dtype='int64'), np.array(IDTexx.second, dtype='int64'))
Cexx = TMPexx.shape[0]

# CARGO DATOS
RUTAorg = "{}{}/{}/{}/{}_{}{}_{}{}".format(RUTAori, 'datos', CODsat, 'solar', CODsat, CODprd, 'e01', str(YEA), '.csv')
print(RUTAorg)
ORG = pd.read_csv(RUTAorg, header=None, dtype=np.float64)
DAT = ORG[7]
MSK = ORG[8]

data = np.zeros((Cexx,2))
data.fill(np.NaN)

for k in range(0, Cexx):
    ii = k*paso
    jj = ii + paso - 1
    if np.sum(MSK[ii:jj])<paso/4:
        data[k, 0] = np.mean(DAT[ii:jj])
        data[k, 1] = 0
    else:
        data[k, 1] = 1
        
RUTAdat = "{}{}/{}/{}/{}_{}{}_{}{}".format(RUTAori, 'datos', CODsat, 'solar', CODsat, CODprd, CODsal, str(YEA), '.csv')
guardar_CSV(RUTAdat, 
np.array([ TMPexx.year, TMPexx.dayofyear, TMPexx.month, TMPexx.day, TMPexx.hour, TMPexx.minute,  COZexx, data[:,0], data[:,1]]),
np.array([    '{:.0f}',         '{:.0f}',     '{:.0f}',   '{:.0f}',    '{:.0f}',      '{:.0f}','{:.5f}',  '{:.1f}',  '{:.0f}']))

plt.figure(1)
plt.plot(TMPe01.T, DAT, 'b')
plt.plot(IDTexx.T, data[:, 0], 'r')
plt.show()

plt.figure(2)
plt.plot(COZexx, data[:, 0], '.r')
plt.show()

plt.figure(3)
plt.plot(IDTexx.T, data[:, 0], '-r')
plt.plot(IDTexx.T, 1000*COZexx, '-b')
plt.show()
