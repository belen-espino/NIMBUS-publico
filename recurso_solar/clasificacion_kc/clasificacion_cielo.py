import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA, EMPRESA

import time
import pandas as pd
import matplotlib.pyplot as plt
from recurso_solar.utils.utils_general import concatenar_dfs, set_plot_style
from recurso_solar.modelo_gti import calcular_variables_solares, calcular_seguimiento, calcular_gti
import os
import numpy as np

from config import sitio_planta, seguidor_planta, rho
from modelo_planta.inversor_completo import inversor, CONFIG_PLANTA

RUTA_INV = rutas.DATOS_CRUDOS_INVERSORES
RUTA_ELIM = rutas.DATOS_PROCESADOS / "eliminados_bandas.csv"
ruta_temp = rutas.TEMPERATURAS
ruta_out = rutas.IMAGENES / "recurso_solar" / "clasificacion_cielo"
INICIO = '2024-06-30'
FIN = '2024-07-02'  # inclusive: toma el día completo

UMBRAL_IRR = 100.0  # W/m², típico entre 50 y 200
UMBRAL_POT = 0.05  # 5% de la potencia nominal/pico del inverso
if not os.path.exists(ruta_out):
    os.makedirs(ruta_out)
concatenar = False  # True para concatenar los archivos de inversores y generar el archivo inversores_filtrados.csv
set_plot_style()
if concatenar:
    archivos_todos = os.listdir(RUTA_INV)
    archivos = [
        file for file in archivos_todos
        if f"{EMPRESA}_Inversores_202" in file and "$" not in file
    ]

    df_elim = pd.read_csv(RUTA_ELIM, index_col=0)
    df_elim.index = pd.to_datetime(df_elim.index)
    # Leo archivos de GHI crudos
    df = concatenar_dfs(RUTA_INV, archivos)
    df.set_index("Fecha", inplace=True)
    df.sort_index(inplace=True)
    df.index = pd.to_datetime(df.index)
    idx = df.index.intersection(df_elim.index)
    df.loc[idx] = np.nan
    df.to_csv(rutas.DATOS_PROCESADOS / "inversores_filtrados.csv")
    raise SystemExit("Archivo generado")
else:
    df = pd.read_csv(rutas.DATOS_PROCESADOS / "inversores_filtrados.csv",
                     index_col=0)
    df.index = pd.to_datetime(df.index)

# Leo GHI clearsky
df_mcclear = pd.read_csv(rutas.MCCLEAR,
                         skiprows=37,
                         sep=';')
print(df_mcclear.columns)
df_mcclear['Observation period'] = pd.to_datetime(
    df_mcclear['Observation period'].str.split('/').str[0])
df_mcclear.set_index('Observation period', inplace=True)
df_mcclear.index = pd.to_datetime(df_mcclear.index)
df_mcclear.index = df_mcclear.index - pd.Timedelta(hours=3)
df_mcclear = df_mcclear * 60

df_mcclear = df_mcclear.resample('5min', label='right').mean()

ghi_cs = df_mcclear['Clear sky GHI']
dni_mcclear = df_mcclear['Clear sky BNI']
dhi_mcclear = df_mcclear['Clear sky DHI']
sep = pd.DataFrame({
    "dni": dni_mcclear,
    "dhi": dhi_mcclear,
})

# Calculo GTI clear sky
solar = calcular_variables_solares(ghi_cs, sitio_planta)
cos_z = solar["cos_z"]
track = calcular_seguimiento(solar, seguidor_planta)
gti_df = calcular_gti(ghi_cs, sep, solar, track, albedo=rho)
gti = gti_df["gti"]

# Importación y extracción del perfil de temperatura ambiente (Meteo CT1)
df_temp = pd.read_csv(ruta_temp, index_col=0)
df_temp.index = pd.to_datetime(df_temp.index)
temp_1 = df_temp[f"{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)"]
temp_2 = df_temp[f"{NOMBRE_PLANTA} - Meteo CT2 - METEO TEMPERATURA AMBIENTE (ºC)"]
temp = pd.concat([temp_1, temp_2], axis=1).mean(axis=1)
df.columns = df.columns.str.lower()
print(df.columns)
print(df.index)

## Calculo kpv
df_kpv = pd.DataFrame(index=df.index)

# Calculo potencia clearsky
for inv in CONFIG_PLANTA.keys():
    pac_inv_ct_w, pdc_neta_w, pac = inversor(gti, temp, inv)
    pac_kw = pd.Series(pac / 1000.0,
                       index=df.index)  # si ya es Serie: pac / 1000.0

    inv_pt = inv.replace('-', '.')
    ct = inv_pt.split('.')[0]

    cols_irr = [
        f'{NOMBRE_PLANTA.lower()} - meteo ct{ct} - piranometro norte (w/m2)',
        f'{NOMBRE_PLANTA.lower()} - meteo ct{ct} - piranometro sur (w/m2)',
    ]
    col_pot = f'{NOMBRE_PLANTA.lower()} - inverter {inv_pt} - potencia activa (kw)'
    pot_real_p = df[col_pot]
    irr_media_p = df[cols_irr].mean(axis=1)

    mask = (irr_media_p > UMBRAL_IRR) & (pac_kw > UMBRAL_POT * pac_kw.max())

    kpv = (pot_real_p / pac_kw).where(mask)
    df_kpv[inv] = kpv
    # --- recorte temporal ---
    pac_kw_p = pac_kw.loc[INICIO:FIN]
    pot_real_p = df[col_pot].loc[INICIO:FIN]
    irr_media_p = df[cols_irr].loc[INICIO:FIN].mean(axis=1)

    fig, (ax1, ax2) = plt.subplots(2,
                                   1,
                                   sharex=True,
                                   figsize=(10, 7),
                                   gridspec_kw={'height_ratios': [2, 1]})

    # --- arriba: potencia ---
    ax1.plot(pac_kw_p, label="Potencia clearsky")
    ax1.plot(pot_real_p, label="Potencia real")
    ax1.set_ylabel("Potencia (kW)")
    ax1.set_title(f"Inversor {inv_pt} (CT{ct})")
    ax1.legend(loc='lower right')
    ax1.grid(alpha=0.3)

    # --- abajo: irradiancia ---
    ax2.plot(irr_media_p,
             color="tab:orange",
             label=f"Irradiancia media CT{ct}")
    ax2.set_ylabel("Irradiancia (W/m²)")
    ax2.set_xlabel("Tiempo")
    ax2.legend(loc='lower right')
    ax2.grid(alpha=0.3)

    fig.autofmt_xdate()
    plt.tight_layout()
    fig.savefig(os.path.join(ruta_out, f'potencias_{INICIO}_{inv}.png'),
                dpi=150)
    plt.close(fig)

# plt.figure(figsize=(10, 5))
# for col in df_kpv.columns:
#     plt.plot(df_kpv[col], label=col)
# plt.title("KPV por inversor")
# plt.xlabel("Tiempo")
# plt.ylabel("KPV")
# plt.legend(ncol=5,
#            loc='upper left',
#            bbox_to_anchor=(1.01, 1.0),
#            fontsize=8,
#            frameon=False)
# plt.grid(alpha=0.3)
# plt.tight_layout()
# plt.show()
