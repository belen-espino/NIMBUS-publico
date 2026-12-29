import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import LATITUD_ESTACION, LONGITUD_ESTACION

import pvlib
from pvlib.location import Location
from pvlib.pvsystem import PVSystem
import pandas as pd
import matplotlib.pyplot as plt


# Especificaciones técnicas de los módulos (hoja de datos)
celltype = "monoSi"
pdc0 = 555
v_mp = 31.8
i_mp = 17.45
v_oc = 38.1
i_sc = 18.56
alpha_sc = 0.0004 * i_sc
beta_voc = -0.0025 * v_oc
gamma_pdc = -0.34
cells_in_series = 55
temp_ref = 25

# Parámetros de la funcion Location:
latitude = LATITUD_ESTACION  # estación meteo (Datos/privado.json)
longitude = LONGITUD_ESTACION
tz = "America/Montevideo"
altitude = 50
name = "PLANTA PV"

location = Location(
    latitude=latitude, longitude=longitude, tz=tz, altitude=altitude, name=name
)

surface_tilt = 45  # Inclinación de la mesa
surface_azimuth = 0  # hacia donde apunta la mesa (en este caso este)

start = "2020-02-01 00:00"
end = "2020-02-01 23:50"

poa_data_2020 = pd.read_csv(rutas.DATOS_INVERSOR / "obsoletos" / "poa_data_2020.csv", index_col=0)
poa_data_2020.index = pd.date_range(
    start="2020-01-01 00:00", periods=len(poa_data_2020), freq="h"
)
poa_data = poa_data_2020[start:end]

# Solar positions
solarpos = location.get_solarposition(
    times=pd.date_range(start=start, end=end, freq="h")
)

# Angulo de incidencia
aoi = pvlib.irradiance.aoi(
    surface_tilt, surface_azimuth, solarpos.apparent_zenith, solarpos.azimuth
)

# Es un factor que corrige la irradiancia cuando la luz no llega perpendicular al panel. iam
iam = pvlib.iam.ashrae(aoi)

effective_irradiance = poa_data["poa_direct"] * iam + poa_data["poa_diffuse"]

temp_cell = pvlib.temperature.faiman(
    poa_data["poa_global"], poa_data["temp_air"], poa_data["wind_speed"]
)


# Convierte la hoja de datos en un modelo físico del panel.
I_L_ref, I_o_ref, R_s, R_sh_ref, a_ref, Adjust = pvlib.ivtools.sdm.fit_cec_sam(
    celltype=celltype,
    v_mp=v_mp,
    i_mp=i_mp,
    v_oc=v_oc,
    i_sc=i_sc,
    alpha_sc=alpha_sc,
    beta_voc=beta_voc,
    gamma_pmp=gamma_pdc,
    cells_in_series=cells_in_series,
    temp_ref=temp_ref,
)
# Te da los parámetros del modelo en cada instante.
cec_params = pvlib.pvsystem.calcparams_cec(
    effective_irradiance,
    temp_cell,
    alpha_sc,
    a_ref,
    I_L_ref,
    I_o_ref,
    R_sh_ref,
    R_s,
    Adjust,
)

# -----------------------------------------------------------------------------------
# VERIFICACION DEL MODELO
# -----------------------------------------------------------------------------------
# Calcular el output dc, calculando el mpp

mpp = pvlib.pvsystem.max_power_point(*cec_params, method="newton")

mpp.plot(figsize=(16, 9))
plt.show()

fig, ax1 = plt.subplots(figsize=(16, 9))

# Potencia (eje izquierdo)
mpp["p_mp"].plot(ax=ax1)
ax1.set_ylabel("Potencia [W]")
ax1.set_title("Potencia DC vs Irradiancia")
# Grid vertical (por hora) desde eje principal
ax1.grid(axis="x", linestyle="--")

# Irradiancia (eje derecho)
ax2 = ax1.twinx()
poa_data["poa_global"].plot(ax=ax2, linestyle="--")
ax2.set_ylabel("Irradiancia [W/m²]")
# Grid horizontal (irradiancia)
ax2.grid(axis="y", linestyle="--")


ax1.set_xticks(mpp.index)
ax1.tick_params(axis="x", rotation=45)
plt.show()

# 15HS APORX 1000W/m2
print(f'El MPP para 15hs: {mpp.loc["2020-02-01 15:00"]}')

pot = 555 * (1 - 0.0034 * (temp_cell.loc["2020-02-01 15:00"] - 25))

print(f"La potencia teórica DC = {pot}")

# 16HS APROX 800W/m2
print(f'El MPP para 16hs:{mpp.loc["2020-02-01 16:00"]}')

pot = 440 * (1 - 0.0034 * (temp_cell.loc["2020-02-01 16:00"] - 25))

print(f"La potencia teórica DC = {pot}")

# 17HS APROX 600W/m2
print(f'El MPP para 17hs:{mpp.loc["2020-02-01 17:00"]}')

pot = 330 * (1 - 0.0034 * (temp_cell.loc["2020-02-01 17:00"] - 25))

print(f"La potencia teórica DC = {pot}")

# 18HS APROX 400W/m2
print(f'El MPP para 18hs:{mpp.loc["2020-02-01 18:00"]}')

pot = 220 * (1 - 0.0034 * (temp_cell.loc["2020-02-01 18:00"] - 25))

print(f"La potencia teórica DC = {pot}")

# 20HS APROX 200W/m2
print(f'El MPP para 20hs:{mpp.loc["2020-02-01 20:00"]}')

pot = 110 * (1 - 0.0034 * (temp_cell.loc["2020-02-01 20:00"] - 25))

print(f"La potencia teórica DC = {pot}")

# -----------------------------------------------------------------------------------
# FIN VERIFICACION DEL MODELO
# -----------------------------------------------------------------------------------

# system = PVSystem(modules_per_string=1, strings_per_inverter=1)
# dc_scaled=system.scale_voltage_current_power(mpp)

# dc_scaled.plot(figsize=(16,9))
# plt.show()


# result_dc=pvlib.pvsystem.pvwatts_dc(effective_irradiance,
#                                      temp_cell,
#                                      pdc0,
#                                      gamma_pdc=gamma_pdc,
#                                      temp_ref=25)

# result_dc.plot(figsize=(16,9))
# plt.title("DC Power")
# plt.show()
