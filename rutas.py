"""
Rutas del proyecto NIMBUS (única fuente de verdad).

Todas las rutas son absolutas y se calculan a partir de la ubicación de este
archivo, así que los scripts funcionan sin importar desde qué carpeta se
ejecuten.

Uso desde un script en una subcarpeta (N = niveles hasta la raíz):

    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[N]))
    import rutas

    df = pd.read_csv(rutas.DATOS_PROCESADOS / "potencia_activa_exportada.csv")
    fig.savefig(rutas.carpeta(rutas.IMAGENES / "equipos") / "figura.png")

Organización:
    Datos/       -> datos de entrada (ignorado por git, confidencial).
                    Las carpetas "Datos crudos inversores <planta>",
                    "Datos plantas PV cubico" y "Datos solares <planta>" se
                    mantienen tal cual las entregó la empresa (el nombre real
                    de la planta se lee de Datos/privado.json, ver privado.py).
    imagenes/    -> figuras generadas por los scripts, por tema.
    resultados/  -> tablas / métricas generadas por los scripts, por tema.
"""

from pathlib import Path

from privado import NOMBRE_PLANTA

# ============================================================
#  Raíz del repositorio
# ============================================================
RAIZ = Path(__file__).resolve().parent

# ============================================================
#  Datos de entrada (Datos/ está en .gitignore)
# ============================================================
DATOS = RAIZ / "Datos"

# Carpetas originales de la empresa (no se reorganizan)
DATOS_CRUDOS_INVERSORES = DATOS / f"Datos crudos inversores {NOMBRE_PLANTA}"
DATOS_SOLARES = DATOS / f"Datos solares {NOMBRE_PLANTA}"
DATOS_SOLARES_CRUDOS = DATOS_SOLARES / "Datos crudos"
DATOS_PLANTAS_CUBICO = DATOS / "Datos plantas PV cubico"

# Datos procesados por nosotros (GHI/GTI filtradas, potencias, matrices, ...)
DATOS_PROCESADOS = DATOS / "Datos_procesados"

# Curvas de eficiencia del inversor (hoja de datos)
DATOS_INVERSOR = DATOS / "Datos_inversor"

# Archivos de uso frecuente
MCCLEAR = DATOS / "McClear.csv"
TEMPERATURAS = DATOS / "temperaturas.csv"
LCIM = DATOS / "P20_GHI_R7_all_2018-01-01_2025-04-08_HR_S10.csv"
HINCAS = DATOS / "027.02-220-311-PL-118-RevBa-Análisis de Hincas.xlsx"
VIENTO_INUMET = DATOS / "inumet_intensidad_de_viento.csv"
PRECIPITACION_INUMET = DATOS / "inumet_precipitacion_acumulada_horaria.csv"
ANGULO_TIEMPO = DATOS / "angulo_tiempo.csv"
STRINGS_XY = DATOS_PROCESADOS / "strings_xy.csv"
INVERSORES_XY = DATOS_PROCESADOS / "inversores_xy.csv"

# ============================================================
#  Salidas generadas por los scripts
# ============================================================
IMAGENES = RAIZ / "imagenes"
RESULTADOS = RAIZ / "resultados"

# Series de escenarios sintéticos (generadas en escenarios/, entrada de la
# simulación de escenarios)
ESCENARIOS_SERIES = RAIZ / "escenarios" / "series"


def carpeta(ruta) -> Path:
    """Crea la carpeta (y sus padres) si no existe y la devuelve como Path."""
    ruta = Path(ruta)
    ruta.mkdir(parents=True, exist_ok=True)
    return ruta
