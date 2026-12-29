from dataclasses import dataclass

# Nombre real (sólo en Datos/privado.json) y alias público de la planta
from privado import NOMBRE_PLANTA, ALIAS_PLANTA, EMPRESA, NOMBRE_PLANTA_FIJA  # noqa: F401
# Coordenadas reales (sólo en Datos/privado.json)
from privado import LATITUD, LONGITUD, LATITUD_ESTACION, LONGITUD_ESTACION  # noqa: F401

# ============================================================
#  Constantes crudas (las consumen varios scripts)
# ============================================================

# --- Inversor --- #
cant_modulos_string = 36
cant_string_paralelo = 14
eta_inv_euro = 0.988
eta_inv_max = 0.99
P_ac_nominal_inv = 215000  # W
V_dco_inv = 1080  # V
P_so_inv = 350  # W
P_nt_inv = 0  # W

# --- Modulo --- #
specs_555 = {
    "celltype": "monoSi",
    "v_mp": 31.8,
    "i_mp": 17.45,
    "v_oc": 38.1,
    "i_sc": 18.56,
    "alpha_sc": 18.56 * 0.0004,
    "beta_voc": 38.1 * (-0.0025),
    "gamma_pmp": -0.34,
    "cells_in_series": 55,
    "temp_ref": 25,
    "eficiencia": 21.2,
}
specs_550 = {
    "celltype": "monoSi",
    "v_mp": 31.6,
    "i_mp": 17.40,
    "v_oc": 37.9,
    "i_sc": 18.52,
    "alpha_sc": 18.52 * 0.0004,
    "beta_voc": 37.9 * (-0.0025),
    "gamma_pmp": -0.34,
    "cells_in_series": 55,
    "temp_ref": 25,
    "eficiencia": 21,
}

ancho_panel = 2.382  # m
separacion = 5  # m

# --- Planta (sitio + geometría del seguidor) --- #
LATdeg = LATITUD  # centro de la planta (Datos/privado.json)
LONdeg = LONGITUD
alt = 50
desnivel = 12.23  # metros aprox
distancia_NS = 428.31  # metros aprox
pendiente_grados = 1.356  # calculado en azimuths.py
slope_azimuth = 15.1
axis_azimuth = 1.4  # Google Earth
rho = 0.20  # albedo del terreno (valor típico)
UTC = -3  # Uruguay
LIM_COSZ = 0.1219  # cos del cenit mínimo para análisis

location = {
    "latitude": LATdeg,
    "longitude": LONdeg,
    "tz": "America/Montevideo",
    "altitude": alt,
    "name": ALIAS_PLANTA,
}
mesa_fija = {"tilt": 35, "azimuth": 0}

# ============================================================
#  Configuración estructurada (para el modelo de GTI)
# ============================================================


@dataclass(frozen=True)
class ConfigSitio:
    lat: float
    lon: float
    altitud: float = 50.0
    tz: str = "America/Montevideo"
    utc: int = -3
    nombre: str = ALIAS_PLANTA


@dataclass(frozen=True)
class ConfigSeguidor:
    axis_tilt: float  # pendiente_grados
    axis_azimuth: float
    slope_azimuth: float
    ancho_panel: float
    separacion: float
    max_angle: tuple = (-50, 50)

    @property
    def gcr(self) -> float:
        return self.ancho_panel / self.separacion


# Instancias de la planta — derivadas de las constantes de arriba (única fuente de verdad)
sitio_planta = ConfigSitio(
    lat=LATdeg, lon=LONdeg, altitud=alt, tz=location["tz"], utc=UTC
)

seguidor_planta = ConfigSeguidor(
    axis_tilt=pendiente_grados,
    axis_azimuth=axis_azimuth,
    slope_azimuth=slope_azimuth,
    ancho_panel=ancho_panel,
    separacion=separacion,
)
