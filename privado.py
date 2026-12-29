"""
Información confidencial de la planta.

Los valores reales NO están en el repositorio: se leen de Datos/privado.json
(Datos/ está en .gitignore). Formato del archivo:

    {
        "nombre_planta": "<nombre real de la planta>",
        "empresa": "<prefijo de los reportes de la empresa, p. ej. <empresa>_Inversores_...>",
        "nombre_planta_fija": "<nombre real de la planta de mesas fijas>",
        "latitud": <latitud del centro de la planta [°]>,
        "longitud": <longitud del centro de la planta [°]>,
        "latitud_estacion": <latitud de la estación meteorológica [°]>,
        "longitud_estacion": <longitud de la estación meteorológica [°]>
    }

Los nombres reales se necesitan porque los archivos crudos de la empresa los
usan en los nombres de columnas (p. ej. "<nombre> - Meteo CT1 - ...") y en los
nombres de carpetas y archivos de Datos/. En textos, títulos y comentarios del
código se usa el alias público ALIAS_PLANTA.
"""

import json
import math
import warnings
from pathlib import Path

ARCHIVO_PRIVADO = Path(__file__).resolve().parent / "Datos" / "privado.json"

# Nombre con el que se refiere a la planta en todo lo que se publica
ALIAS_PLANTA = "Planta PV"

try:
    _privado = json.loads(ARCHIVO_PRIVADO.read_text(encoding="utf-8"))
except FileNotFoundError:
    warnings.warn(
        f"No se encontró {ARCHIVO_PRIVADO}. Crealo (ver privado.py) para poder "
        "leer los datos de la planta.",
        stacklevel=2,
    )
    _privado = {}


def _dato(clave, defecto):
    if clave not in _privado:
        if _privado:
            warnings.warn(f"Falta '{clave}' en {ARCHIVO_PRIVADO}.", stacklevel=3)
        return defecto
    return _privado[clave]


# Nombres reales (sólo para leer columnas / carpetas / archivos de los datos crudos)
NOMBRE_PLANTA = _dato("nombre_planta", "PLANTA")
EMPRESA = _dato("empresa", "EMPRESA")
NOMBRE_PLANTA_FIJA = _dato("nombre_planta_fija", "PLANTA_FIJA")

# Ubicación (NaN si no está el archivo: los cálculos solares darán NaN)
LATITUD = float(_dato("latitud", math.nan))
LONGITUD = float(_dato("longitud", math.nan))
LATITUD_ESTACION = float(_dato("latitud_estacion", math.nan))
LONGITUD_ESTACION = float(_dato("longitud_estacion", math.nan))
