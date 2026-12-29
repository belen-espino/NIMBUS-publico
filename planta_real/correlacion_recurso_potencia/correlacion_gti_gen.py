import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA, EMPRESA

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from recurso_solar.utils.utils_general import concatenar_dfs

# Defino rutas y leo datos de GTI e inversores
path_inversor = rutas.DATOS_CRUDOS_INVERSORES
datos_inv = os.listdir(path_inversor)
datos_inv = [i for i in datos_inv if f'{EMPRESA}_Inversores_202' in i]

df_inv = concatenar_dfs(path_inversor, datos_inv)
df_inv.index = pd.to_datetime(df_inv['Fecha'])
df_inv = df_inv.sort_index()

inv_1_04 = df_inv[f'{NOMBRE_PLANTA} - Inverter 1.04 - POTENCIA ACTIVA (kW)']
GTI_norte_inv = df_inv[f'{NOMBRE_PLANTA} - Meteo CT1 - PIRANOMETRO NORTE (W/m2)']
GTI_norte_inv[GTI_norte_inv < 0] = np.nan

#############################################
# Leo archivos GTI medidos, hago limpieza y los ordeno por fecha
df_solar = pd.read_csv(rutas.DATOS_PROCESADOS / 'GTI_procesada.csv',
                       index_col=0)
df_solar.index = pd.to_datetime(df_solar.index)
df_solar = df_solar.sort_index()
GTI_norte_solar = df_solar['GTI_CT1_NORTE']
GTI_norte_solar[GTI_norte_solar < 0] = np.nan

fig, ax1 = plt.subplots(figsize=(10, 6))

ax1.set_xlabel('Fecha')
ax1.set_ylabel('Potencia Activa (kW)')
ax1.plot(inv_1_04.index,
         inv_1_04.values,
         label='Potencia Activa Inversor 1.04 (kW)',
         color='tab:blue')
ax1.tick_params(axis='y')

ax2 = ax1.twinx()
ax2.set_ylabel('GTI (W/m²)')
ax2.plot(GTI_norte_solar.index,
         GTI_norte_solar.values,
         label='GTI Norte - Solar',
         color='tab:orange')
ax2.plot(GTI_norte_inv.index,
         GTI_norte_inv.values,
         label='GTI Norte - Inversor',
         color='tab:green')
ax2.tick_params(axis='y')

# Combinar leyendas
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

plt.title(
    'Comparación GTI Norte - Solar vs Inversor y Potencia Activa Inversor 1.04'
)
plt.grid()
plt.tight_layout()

plt.show()

plt.figure(figsize=(10, 6))
plt.scatter(GTI_norte_inv.values,
            inv_1_04.values,
            color='tab:purple',
            alpha=0.4,
            s=3)
plt.grid()
plt.xlabel('GTI Norte - Inversor (W/m²)')
plt.ylabel('Potencia Activa Inversor 1.04 (kW)')
plt.title(
    'Correlación entre GTI Norte - Inversor y Potencia Activa Inversor 1.04')
plt.show()
