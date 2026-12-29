"""
Script para graficar los datos de gti. Se grafican diagrama solar y matriz de datos.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas


import pandas as pd
import os
import matplotlib.pyplot as plt

from recurso_solar.utils.programas_Agustin.FunPy.ver_datos_graficas import *
from config import LATdeg, LONdeg


df_gti = pd.read_csv(rutas.DATOS_PROCESADOS / 'GTI_procesada_v6.csv',
                     index_col=0)
df_gti.index = pd.to_datetime(df_gti.index)
CSZ = df_gti.CSZ

CT = ['CT1', 'CT2']
cardinal = ['NORTE', 'SUR']

for ct in CT:
    for car in cardinal:
        gti = df_gti[f'GTI_{ct}_{car}']
        gti[CSZ < 0] = 0
        print(f"\nGraficando datos de GTI - {ct} - {car}")
        graficar_datos_estacion(gti, df_gti.index, 5, f'{ct} - {car}', -3,
                                'GTI', 1300)
        diagrama_solar(gti, df_gti.index, 5, f'{ct} - {car}', LATdeg, LONdeg,
                       0, 'Etc/GMT+3')

        plt.figure()
        plt.scatter(CSZ, gti, s=3, alpha=0.5)
        plt.grid()
        plt.xlabel('CSZ')
        plt.ylabel('GTI (W/m2)')

        plt.figure()
        plt.plot(gti)
        plt.xlabel('Fecha')
        plt.ylabel('GTI (W/m2)')
        plt.grid()
        plt.show()
