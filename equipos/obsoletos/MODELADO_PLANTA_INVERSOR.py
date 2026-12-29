import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import pvlib
from pvlib.location import Location
from pvlib.pvsystem import PVSystem
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# DICCIONARIO
import os

# Obtiene el directorio actual y sube un nivel (la carpeta raíz 'NIMBUS')

# Ahora sí, importa tu módulo
import config as config

# =========================================================

# --- 1. MODELO DEL MÓDULO (Trina Vertex 555W) ---


# --- 2. UBICACIÓN Y DATOS CLIMÁTICOS ---
location = Location(
    latitude=config.location["latitude"],
    longitude=config.location["longitude"],
    tz=config.location["tz"],
    altitude=config.location["altitude"],
    name=config.location["name"],
)

surface_tilt = 45
surface_azimuth = 0

start, end = "2020-02-01 00:00", "2020-02-01 23:50"
poa_data_2020 = pd.read_csv(rutas.DATOS_INVERSOR / "obsoletos" / "poa_data_2020.csv", index_col=0)
poa_data_2020.index = pd.date_range(
    start="2020-01-01 00:00", periods=len(poa_data_2020), freq="h"
)
poa_data = poa_data_2020[start:end]

solarpos = location.get_solarposition(times=poa_data.index)
aoi = pvlib.irradiance.aoi(
    surface_tilt, surface_azimuth, solarpos.apparent_zenith, solarpos.azimuth
)
iam = pvlib.iam.ashrae(aoi)
effective_irradiance = poa_data["poa_direct"] * iam + poa_data["poa_diffuse"]
temp_cell = pvlib.temperature.faiman(
    poa_data["poa_global"], poa_data["temp_air"], poa_data["wind_speed"]
)

# --- 3. CÁLCULO DE PARÁMETROS FÍSICOS (CEC) ---
I_L_ref, I_o_ref, R_s, R_sh_ref, a_ref, Adjust = pvlib.ivtools.sdm.fit_cec_sam(
    celltype=config.specs_555["celltype"],
    v_mp=config.specs_555["v_mp"],
    i_mp=config.specs_555["i_mp"],
    v_oc=config.specs_555["v_oc"],
    i_sc=config.specs_555["i_sc"],
    alpha_sc=config.specs_555["alpha_sc"],
    beta_voc=config.specs_555["beta_voc"],
    gamma_pmp=config.specs_555["gamma_pmp"],
    cells_in_series=config.specs_555["cells_in_series"],
    temp_ref=config.specs_555["temp_ref"],
)

cec_params = pvlib.pvsystem.calcparams_cec(
    effective_irradiance,
    temp_cell,
    config.specs_555["alpha_sc"],
    a_ref,
    I_L_ref,
    I_o_ref,
    R_sh_ref,
    R_s,
    Adjust,
)

# MPP de un solo módulo
mpp_inv = pvlib.pvsystem.max_power_point(*cec_params, method="newton")

# --- 4. ESCALADO A NIVEL DE INVERSOR (INV-1-01) ---


system = PVSystem(
    modules_per_string=config.cant_modulos_string,
    strings_per_inverter=config.cant_string_paralelo,
)

# dc_scaled ya contiene la suma de los 13 strings (V * 36 e I * 13)
dc_scaled = system.scale_voltage_current_power(mpp_inv)

# --- 5. MODELADO DEL INVERSOR (Huawei SUN2000-185KTL-H1) ---
inverter_params = {
    "Paco": 200000,  # Potencia Nominal AC
    "Pdco": 202020,  # Potencia DC de referencia para eficiencia
    "Vdco": 1080,  # Tensión nominal DC
    "Pso": 150,  # Consumo propio (Startup power)
    "Pnt": 10,  # Consumo nocturno (Power consumed at night) [W]
    "C0": -0.0000007,
    "C1": 0.000004,
    "C2": 0.0012,
    "C3": 0.00008,  # Coeficientes SNL
}

# Usamos pvlib.inverter.sandia para evitar el AttributeError
# Este modelo es compatible con los coeficientes C0, C1, C2, C3
ac_output = pvlib.inverter.sandia(dc_scaled["v_mp"], dc_scaled["p_mp"], inverter_params)

# Aplicamos el límite de clipping físico del equipo
ac_output = ac_output.clip(upper=inverter_params["Paco"], lower=0)

# --- 6. VISUALIZACIÓN ---
plt.figure(figsize=(16, 9))
plt.plot(
    dc_scaled["p_mp"],
    label="Potencia DC Total (Entrada)",
    color="orange",
    linestyle="--",
)
plt.plot(ac_output, label="Potencia AC Final (Salida)", color="green", linewidth=2)
plt.title("Simulación Energética INV-1-01: Planta PV")
plt.ylabel("Potencia [W]")
plt.xlabel("Hora del día")
plt.legend()
plt.grid(True)
plt.show()

print(f"Potencia DC instalada: {dc_scaled['p_mp'].max() / 1e3:.2f} kWp")
print(f"Potencia AC pico generada: {ac_output.max() / 1e3:.2f} kW")
