import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from pvlib.ivtools.sdm import fit_cec_sam
from pvlib.pvsystem import calcparams_cec, singlediode
from pvlib.temperature import sapm_cell
from pvlib.inverter import pvwatts

from config import specs_550, specs_555, cant_modulos_string, cant_string_paralelo, eta_inv_max, eta_inv_euro, P_ac_nominal_inv

# Leo archivo donde dice que dias son dias claros
df_dias_claros = pd.read_csv(rutas.DATOS_PROCESADOS / 'dias_claros_mcclear.csv',
                             index_col=0)
df_dias_claros.index = pd.to_datetime(df_dias_claros.index)
is_clear = df_dias_claros['is_clear']
ghi_cs = df_dias_claros['ghi_mcclear']

# Leo  archivo con datos de los inversores
df_inv = pd.read_csv(rutas.DATOS_PROCESADOS / 'inversores_completo.csv',
                     index_col=0)
df_inv.index = pd.to_datetime(df_inv.index)
df_inv = df_inv.loc[is_clear]  # filtro solo días claros

inv_1_04 = df_inv[f'{NOMBRE_PLANTA} - Inverter 1.04 - POTENCIA ACTIVA (kW)']
GTI_norte_inv = df_inv[f'{NOMBRE_PLANTA} - Meteo CT1 - PIRANOMETRO NORTE (W/m2)']
GTI_norte_inv[GTI_norte_inv < 0] = np.nan
GTI_norte_inv = GTI_norte_inv[~GTI_norte_inv.index.duplicated(keep='first')]

df_temp = pd.read_csv(rutas.TEMPERATURAS,
                      index_col=0)
df_temp.index = pd.to_datetime(df_temp.index)
df_temp = df_temp.loc[is_clear]  # filtro solo días claros
temp_celda_norte = df_temp[
    f'{NOMBRE_PLANTA} - Meteo CT1 - SENSOR TEMPERATURA DE CELDA MEDIO (ºC)']
temp_amb_ct1 = df_temp[f'{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)']

#Elijo modulo
specs = specs_555
result = fit_cec_sam(**specs)

# Desempaquetar resultado de fit_cec_sam
I_L_ref, I_o_ref, R_s, R_sh_ref, a_ref, Adjust = result

# Temperatura de celda (usá datos reales si los tenés)
temp_cell_modelada = sapm_cell(
    poa_global=GTI_norte_inv,
    temp_air=temp_amb_ct1,  # reemplazá con tu serie de temp ambiente
    wind_speed=1,  # reemplazá con tu serie de viento
    a=-3.56,
    b=-0.0750,
    deltaT=3,
)

# plt.figure(figsize=(10, 6))
# plt.scatter(temp_celda_norte.index,
#             temp_celda_norte.values,
#             label='Temp celda medida (°C)',
#             s=5)
# plt.scatter(temp_cell_modelada.index,
#             temp_cell_modelada.values,
#             label='Temp celda modelada (°C)',
#             s=5)
# plt.xlabel('Fecha')
# plt.ylabel('Temperatura (°C)')
# plt.title('Comparación temperatura de celda medida vs modelada')
# plt.legend()
# plt.grid()
# plt.show()

x = np.linspace(0, 70, 100)
plt.figure(figsize=(10, 6))
common_index = temp_celda_norte.index.intersection(temp_cell_modelada.index)
plt.scatter(temp_celda_norte.loc[common_index].values,
            temp_cell_modelada.loc[common_index].values,
            color='tab:orange',
            alpha=0.4,
            s=3,
            label='Temp celda medida vs modelada')
plt.plot(x, x, color='black', linestyle='--',
         label='y=x')  # Línea de referencia y=x
plt.grid()
plt.legend()
plt.xlabel('Temp celda medida (°C)')
plt.ylabel('Temp celda modelada (°C)')
plt.title('Temp celda medida vs modelada')
plt.show()

temp_cell = temp_celda_norte
# Parámetros del single-diode a condiciones reales
IL, I0, Rs, Rsh, nNsVth = calcparams_cec(
    effective_irradiance=GTI_norte_inv,
    temp_cell=temp_cell,
    alpha_sc=specs['alpha_sc'],
    a_ref=a_ref,
    I_L_ref=I_L_ref,
    I_o_ref=I_o_ref,
    R_sh_ref=R_sh_ref,
    R_s=R_s,
    Adjust=Adjust,
)

# Resolver → potencia por módulo
dc = singlediode(IL, I0, Rs, Rsh, nNsVth)

# Escalar DC al nivel del inversor
P_dc_inv = dc[
    'p_mp'] * cant_modulos_string * cant_string_paralelo  # W total DC entrando al inversor, tomo que tengo 36 módulos en serie y 14 strings en paralelo (verificar)

# Pasar por modelo de inversor
# pdc0 : potencia DC a la cual el inversor entrega su máxima potencia AC.
P_ac = pvwatts(P_dc_inv,
               pdc0=P_ac_nominal / eta_inv_euro,
               eta_inv_nom=eta_inv_euro)
P_modelo_kW = P_ac / 1000  # kW

# Kpv
Kpv = inv_1_04 / P_modelo_kW

# Visualizar
# fig, ax1 = plt.subplots(figsize=(12, 6))
# ax1.scatter(inv_1_04.index, inv_1_04.values, label='P medida (kW)', s=5)
# ax1.scatter(P_modelo_kW.index,
#             P_modelo_kW.values,
#             label='P modelo (kW)',
#             s=5)
# ax1.set_ylabel('Potencia (kW)')
# ax1.legend()
# ax1.grid()
# plt.title('Potencia medida vs modelo CEC single-diode')
# plt.show()
