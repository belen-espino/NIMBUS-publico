"""
Herramienta EXPLORATORIA (no forma parte del pipeline de calibración) para
investigar la sobreestimación exagerada del modelo: instantes donde el
modelo de planta (SIN el ajuste cuadrático, para diagnosticar el
comportamiento crudo) satura cerca de su techo de capacidad mientras la
potencia medida está claramente por debajo. La hipótesis a probar es que
parte de esto se explica por indisponibilidad de inversores o alarmas
(trackers, etc.) que el modelo no conoce.

Qué hace:

  1. Busca en dos carpetas (una de reportes MENSUALES de disponibilidad de
     inversores y otra de reportes SEMANALES de alarmas) todos los archivos
     .xlsx cuyo nombre contenga "disponibilidad" o "alarmas"
     respectivamente -ignorando cualquier otro archivo que haya en esas
     carpetas- y los concatena en dos tablas únicas.
  2. Identifica los instantes de 10 minutos donde la brecha entre el modelo
     (sin ajustar) y la medida (modelo - medida) es mayor o igual a
     UMBRAL_BRECHA_KW, y los agrupa en EPISODIOS contiguos (en vez de una
     fila por cada punto de 10 minutos). Se usa el tamaño de la brecha y no
     un umbral absoluto de potencia (p. ej. "modelo >= 9900 kW") porque ese
     criterio también capturaba el desajuste RUTINARIO y ya conocido entre
     el techo del modelo y el techo real de exportación medido -que ocurre
     básicamente todos los mediodías despejados y no es lo que se quiere
     diagnosticar acá-, en vez de limitarse a los casos de sobreestimación
     realmente exagerada.
  3. Para cada episodio, cruza su ventana de tiempo contra:
       - Disponibilidad: qué inversores tuvieron disponibilidad < 100% en
         los días que abarca el episodio (resolución diaria, así que es
         indicativo, no exacto a la franja horaria).
       - Alarmas: qué alarmas (con inicio/fin al minuto) se solapan con la
         ventana exacta del episodio.
  4. Arma una tabla resumen, un episodio por fila, marcando si tiene o no
     alguna explicación documentada.

Los nombres de archivo esperados siguen el mismo formato de los ejemplos
que ya compartiste:
  - Disponibilidad: reporte MENSUAL, nombrado con el ÚLTIMO día del mes
    que cubre (ej. "<empresa>_Inversores_disponibilidad_2024_09_30.XLSX").
  - Alarmas: reporte SEMANAL (ej. "<empresa>_-_Alarmas_2023_07_30.XLSX").

== CAMBIO DE GRILLA TEMPORAL: 5 MIN -> 10 MIN ==================================
El GHI final (CT1/CT2 con los huecos rellenados con la serie satelital LCIM,
que es 10 minutal) quedó en una grilla de 10 minutos, con el timestamp de
cada punto etiquetando el FIN del intervalo que agrega (label='right',
closed='right') -misma convención que en diagnostico_puntos_subestimados.py-.
Eso obliga a los mismos ajustes que se hicieron ahí:

  - PX_MIN pasa de 5.0 a 10.0.
  - Potencia y temperatura (que siguen siendo nativamente 5 minutales) se
    remuestrean (promedio) a la misma grilla de 10 min ANTES de cruzarlas
    con el GHI. Los puntos "clavados" que ya identificaste y filtraste en
    la grilla vieja de 5 min (eliminados_bandas_v2.csv) se siguen
    descartando de la potencia ANTES de remuestrear, para que no
    contaminen el promedio de 10 min del bloque al que pertenecían.
  - GHI pasa a leerse de GHI_filtrada_completada_CT1/CT2.csv (ya en la
    grilla de 10 min, con huecos rellenados por LCIM), en vez de los
    archivos crudos de 5 min que se usaban antes.

Además, como el timestamp de cada episodio etiqueta el FIN de su propio
intervalo, un episodio con puntos de grilla [inicio, ..., fin] cubre en
realidad la ventana de tiempo [inicio - PX_MIN, fin]: el primer punto ya
representa datos de los PX_MIN minutos ANTERIORES a su propio timestamp.
Por eso, al cruzar cada episodio contra disponibilidad y alarmas (ver
procesar_criterio), se usa (inicio - PX_MIN) en vez de inicio como límite
inferior de la ventana -si no, una alarma que arrancó (o terminó) dentro de
esos primeros PX_MIN minutos del episodio, pero antes del timestamp
"inicio", se perdería en el cruce-. Este corrimiento ya estaba, de hecho,
implícito en el cálculo de duracion_min (fin - inicio + PX_MIN), que ya
asumía esta misma ventana ampliada.

OJO: con menos puntos por unidad de tiempo, UMBRAL_BRECHA_KW (calibrado
sobre la grilla vieja de 5 min) puede estar capturando una población algo
distinta de episodios que antes -picos muy breves de 1 solo punto de 5 min
quedan diluidos al promediarse dentro de un bloque de 10 min-. Convendría
revisar empíricamente (con el resumen de "candidatos" que imprime
procesar_criterio) si con este umbral siguen apareciendo una cantidad
razonable de episodios, y si no, recalibrarlo.

== ANÁLISIS DE CONTROL: ¿ALARMAS/DISPONIBILIDAD SON REALMENTE DISTINTIVAS? =====
El resumen "explicado" de procesar_criterio (disponibilidad y/o alarma) por
sí solo no dice si esa tasa es alta o baja -para eso hace falta un grupo de
control: ¿qué tan común es tener una alarma/disponibilidad baja en el RESTO
de los datos, no solo en los candidatos?

  - porcentaje_grupo_con_alarma(pac_filtrada, mask_grupo, df_alarmas):
    calcula, para el grupo de puntos que indique `mask_grupo` (podés pasar
    mask_brecha para candidatos, o ~mask_brecha para no candidatos), qué
    porcentaje tiene alguna alarma activa en su ventana real -misma lógica
    de ventana ampliada y de restricción para alarmas "eternas" que usa
    alarmas_superpuestas, pero vectorizada con numpy porque acá se evalúa
    por cada punto individual (decenas de miles), no por episodio-. Llamarla
    con ambas máscaras da dos porcentajes en la MISMA unidad (por punto de
    10 min) y por lo tanto comparables entre sí -a diferencia de comparar
    contra "% episodios con alarma" de df_resumen, que cuenta episodios, no
    puntos, y por eso no es estrictamente comparable-.

  - graficar_histogramas_disponibilidad: en vez del resumen binario
    "< 100 % sí/no", tres histogramas (uno por grupo: candidatos, no
    candidatos, total) de la disponibilidad completa de los inversores, a
    nivel de DÍA ÚNICO (no repetida por cada punto de 10 min: si no, un
    episodio largo pesaría mucho más que uno corto, solo por tener más
    puntos en el mismo día).

Filtro de alarmas "graves" (ver df_alarmas_graves en main): se descubrió,
revisando un archivo real de ejemplo, que la columna "Potencia Pico" es un
valor FIJO por inversor (su potencia nominal/de placa -en la planta solo
aparecen dos valores distintos, uno por "tamaño" de inversor-), y vale 0
para cualquier alarma que NO sea de un inversor (trackers, tableros LV,
CCTV, Tecsystem -que en ese archivo eran el 61 % de las alarmas, casi todas
de 5 minutos de duración: inclinómetro, dirección incorrecta, sobrecorriente
del motor-). Por eso "Potencia Pico > 0" identifica, sin depender del texto
exacto de "Nombre Alarma" (que puede variar entre archivos semanales), las
alarmas atadas a un elemento que realmente produce potencia. Con el archivo
de ejemplo, filtrar por esto bajó la tasa de "no candidatos con alarma" de
34.1 % a 2.5 %, y la de candidatos de 30.8 % a 3.9 % -es decir, se invirtió
el signo: con TODAS las alarmas, los candidatos tenían MENOS alarmas que el
resto (sin asociación, o negativa); filtrando a las graves, los candidatos
pasan a tener MÁS alarmas que el resto (una asociación real, aunque de
magnitud chica). Limitación: los trackers quedan totalmente afuera de este
filtro, así que cualquier efecto real de desalineación de trackers sobre la
producción no se captura acá.
"""
import sys
from pathlib import Path

sys.path.insert(0,
                str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from modelo_planta.planta_completa import planta_completa

# =============================================================================
# 0. CONFIGURACIÓN
# =============================================================================
# Carpetas con los reportes. Pueden tener otros archivos mezclados: el
# script filtra por nombre (ver _listar_archivos), buscando "disponibilidad"
# y "alarmas" respectivamente.
CARPETA_DISPONIBILIDAD = rutas.DATOS_CRUDOS_INVERSORES  # reportes mensuales de disponibilidad
CARPETA_ALARMAS = rutas.DATOS_SOLARES_CRUDOS  # reportes semanales de alarmas

UMBRAL_BRECHA_KW = 2000.0  # se marca un instante si (P_modelo - P_medida) >= esto

# Criterio absoluto original ("modelo >= 9900 kW y medida por debajo de eso").
# Se había dejado de lado porque, con el bug de las alarmas "eternas" sin
# arreglar, cualquier criterio que generara muchos episodios producía un
# archivo de salida gigante. Ahora que ese bug está resuelto (ver
# alarmas_superpuestas), se vuelve a calcular con este criterio también,
# a fin de comparar contra el de brecha.
UMBRAL_CLIPPING_KW = 9900.0

MAX_GAP_EPISODIO = 1  # huecos de <= este tamaño (en puntos de grilla, ahora de
# 10 min) se fusionan al mismo episodio. OJO: con el
# cambio de 5 a 10 min, esto ahora tolera huecos reales
# de hasta 20 min (antes 10) entre puntos candidatos -no
# es necesariamente un error, pero si preferís mantener
# la misma tolerancia real de ~10 min, poné esto en 0.
PX_MIN = 10.0  # paso temporal de la serie [min] (antes 5.0, ver nota de
# cambio de grilla al principio del archivo)

# Fecha "lejana" usada como fin para alarmas sin Desactivación registrada
# (se interpretan como todavía activas). Fija, en vez de pd.Timestamp.max,
# para evitar problemas de resolución (ns vs us) entre versiones de pandas.
FECHA_ALARMA_ABIERTA = pd.Timestamp("2100-01-01")

RUTA_SALIDA_BRECHA = rutas.DATOS_PROCESADOS / "episodios_sobreestimacion_brecha_10min.csv"
RUTA_SALIDA_ABSOLUTO = rutas.DATOS_PROCESADOS / "episodios_sobreestimacion_absoluto_10min.csv"
DIR_IMG = rutas.carpeta(rutas.IMAGENES / "modelo_planta" / "diagnostico")
RUTA_FIGURA_BRECHA = DIR_IMG / "dispersion_sobreestimacion_brecha.png"
RUTA_FIGURA_ABSOLUTO = DIR_IMG / "dispersion_sobreestimacion_absoluto.png"


# =============================================================================
# 0bis. ANÁLISIS DE CONTROL (¿alarma/disponibilidad son distintivas o es ruido
#       de fondo?) Y HISTOGRAMAS DE DISPONIBILIDAD
# =============================================================================
def valores_disponibilidad_para_dias(indices, df_disp):
    """Disponibilidad (%) de TODOS los inversores en los DÍAS ÚNICOS que
    abarca `indices` (no repetida por cada punto de 10 min: si no, un
    episodio largo pesaría mucho más que uno corto en el histograma, solo
    por tener más puntos en el mismo día). Devuelve un array 1D aplanado
    (un valor por día único x inversor); los días sin dato quedan NaN y se
    descartan al graficar."""
    dias_unicos = indices.normalize().unique()
    filas = df_disp.reindex(dias_unicos)
    return filas.to_numpy().flatten()


def graficar_histogramas_disponibilidad(pac_filtrada,
                                        mask_candidatos,
                                        df_disp,
                                        bins=20):
    """Tres histogramas SEPARADOS (una figura cada uno) de la disponibilidad
    (%) de los inversores: (1) solo en los días de los puntos candidatos,
    (2) solo en los días de los no candidatos, (3) en el total de días.
    Complementa el resumen binario "< 100 % sí/no" que ya usa el resto del
    script, mostrando la distribución completa -por si, por ejemplo, los
    candidatos tienden a caer en días de disponibilidad apenas por debajo
    de 100 % (poco relevante) en vez de días con caídas grandes."""
    idx_candidatos = pac_filtrada.index[mask_candidatos]
    idx_no_candidatos = pac_filtrada.index[~mask_candidatos]
    idx_total = pac_filtrada.index

    grupos = [
        ("Candidatos (brecha)", idx_candidatos, "tab:red"),
        ("No candidatos", idx_no_candidatos, "tab:gray"),
        ("Total", idx_total, "tab:blue"),
    ]

    for titulo, idx_grupo, color in grupos:
        valores = valores_disponibilidad_para_dias(idx_grupo, df_disp)
        valores = valores[~np.isnan(valores)]

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.hist(valores,
                bins=bins,
                range=(0, 100),
                color=color,
                edgecolor="black",
                alpha=0.8)
        n_dias = len(idx_grupo.normalize().unique())
        ax.set_xlabel("Disponibilidad de inversores [%]")
        ax.set_ylabel("Cantidad de registros (día x inversor)")
        ax.set_title(
            f"Disponibilidad de inversores — {titulo} (n_días={n_dias})")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        # se muestran todas juntas con el plt.show() que se llama después,
        # en main() -así siguen siendo 3 figuras separadas, cada una en su
        # propia ventana, solo que se despliegan de una sola vez-


def porcentaje_grupo_con_alarma(pac_filtrada,
                                mask_grupo,
                                df_alarmas,
                                px_min=PX_MIN,
                                etiqueta="grupo"):
    """GRUPO DE CONTROL: calcula qué porcentaje de los puntos del grupo
    indicado por `mask_grupo` tuvo alguna alarma activa durante su propia
    ventana real [t - px_min, t] -mismo ajuste de ventana ampliada que se
    usa para cruzar los episodios contra alarmas (ver "inicio_real" en
    procesar_criterio), y la misma restricción para alarmas sin
    Desactivación registrada (solo cuentan si arrancaron dentro de esa
    ventana, para no tratarlas como "eternas")-.

    A diferencia de una versión anterior de esta función (que tenía fijo
    el grupo en "no candidatos"), acá `mask_grupo` es un parámetro: llamala
    con mask_brecha para los candidatos y con ~mask_brecha para los no
    candidatos, así los dos porcentajes quedan en la MISMA unidad (por
    punto de 10 min) y son directamente comparables entre sí -comparar
    esto contra un "% de EPISODIOS con alarma" (como sale de
    df_resumen_brecha) no es del todo justo, porque ahí se cuentan
    episodios, no puntos-.

    Sirve para responder "¿tener una alarma es algo distintivo de los
    episodios de sobreestimación, o es tan común en el resto de los datos
    que no dice mucho por sí solo?". No guarda ningún archivo, solo
    imprime y devuelve el porcentaje.

    Implementación: vectorizada con numpy (no con alarmas_superpuestas
    punto por punto, que sería demasiado lento para decenas de miles de
    puntos), calculando por bloques (CHUNK) para no armar de una sola vez
    una matriz de n_puntos x n_alarmas entera en memoria."""
    idx_grupo = pac_filtrada.index[mask_grupo]
    if len(idx_grupo) == 0:
        print(
            f"[control] No hay puntos en el grupo '{etiqueta}' para evaluar.")
        return 0.0

    t = idx_grupo.values.astype("datetime64[ns]").astype(np.int64)
    ventana_ns = np.int64(px_min * 60 * 1_000_000_000)
    ventana_inicio = t - ventana_ns

    act = df_alarmas["Activados"].to_numpy().astype("datetime64[ns]").astype(
        np.int64)
    des = df_alarmas["Desactivación"].to_numpy().astype(
        "datetime64[ns]").astype(np.int64)
    fecha_abierta_ns = np.int64(FECHA_ALARMA_ABIERTA.value)
    tiene_fin = des < fecha_abierta_ns

    tiene_alarma = np.zeros(len(t), dtype=bool)
    CHUNK = 2000
    for i in range(0, len(t), CHUNK):
        t_c = t[i:i + CHUNK]
        vi_c = ventana_inicio[i:i + CHUNK]
        solapa_normal = (tiene_fin[None, :]
                         & (act[None, :] <= t_c[:, None])
                         & (des[None, :] >= vi_c[:, None]))
        solapa_abierta = ((~tiene_fin)[None, :]
                          & (act[None, :] >= vi_c[:, None])
                          & (act[None, :] <= t_c[:, None]))
        tiene_alarma[i:i + CHUNK] = (solapa_normal
                                     | solapa_abierta).any(axis=1)

    n_total = len(idx_grupo)
    n_con_alarma = int(tiene_alarma.sum())
    pct = 100.0 * n_con_alarma / n_total if n_total else 0.0
    print(f"[control] {etiqueta} con alguna alarma activa en su ventana: "
          f"{n_con_alarma} de {n_total} ({pct:.1f} %)")
    return pct


# =============================================================================
# 1. CARGA DE ARCHIVOS DE DISPONIBILIDAD Y ALARMAS (VARIOS ARCHIVOS -> UNO)
# =============================================================================
def _listar_archivos(carpeta, palabra_clave):
    """.xlsx dentro de `carpeta` cuyo nombre contiene `palabra_clave`
    (sin distinguir mayúsculas/minúsculas ni extensión .xlsx/.XLSX).
    Ignora cualquier otro archivo que pueda haber en la carpeta."""
    carpeta = Path(carpeta)
    if not carpeta.is_dir():
        raise FileNotFoundError(f"No existe la carpeta: {carpeta}")
    archivos = [
        p for p in carpeta.iterdir()
        if p.is_file() and p.suffix.lower() == ".xlsx"
        and palabra_clave.lower() in p.name.lower()
    ]
    return sorted(archivos)


def _leer_hoja_excel(path, sheet_name="Sheet1"):
    """Lee una hoja de un archivo que debería ser .xlsx, con manejo robusto
    de dos problemas comunes en exports de plataformas de monitoreo
    (como la de la empresa):
      (a) el archivo se llama ".xlsx" pero por dentro es en realidad una
          tabla HTML (o un formato distinto), lo que hace que pandas falle
          con "Excel file format cannot be determined";
      (b) el archivo es un .xlsx real pero la hoja no se llama `sheet_name`
          (por ejemplo "Sheet1") sino otra cosa.
    Se intenta, en orden: (1) motor openpyxl con el nombre de hoja pedido,
    (2) motor openpyxl con la PRIMERA hoja del archivo (para el caso (b)),
    (3) autodetección de pandas con el nombre pedido -por si en realidad es
    un .xls legado y hace falta xlrd-, (4) interpretarlo como tabla HTML
    -el caso más común del problema (a)-. Si ninguna funciona, se relanza
    el error original con más contexto para poder revisarlo a mano."""
    try:
        return pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")
    except Exception as err_openpyxl:
        # Python borra la variable de excepción al salir del bloque except,
        # así que hay que guardar el mensaje en un string común para poder
        # usarlo más abajo si las otras estrategias también fallan.
        msg_openpyxl = str(err_openpyxl)
    try:
        df = pd.read_excel(path, sheet_name=0, engine="openpyxl")
        print(
            f"  [aviso] {Path(path).name} no tiene una hoja llamada '{sheet_name}': se usó la primera hoja del archivo."
        )
        return df
    except Exception:
        pass
    try:
        return pd.read_excel(path, sheet_name=sheet_name)
    except Exception:
        pass
    try:
        tablas = pd.read_html(path)
        tabla = max(tablas, key=lambda t: t.shape[1])
        print(
            f"  [aviso] {Path(path).name} no era un .xlsx real: se leyó como tabla HTML."
        )
        return tabla
    except Exception as err_html:
        raise ValueError(
            f"No se pudo leer {path} ni como Excel ni como HTML. Abrilo a mano "
            f"para revisar el formato real del archivo (puede que necesite "
            f"volver a exportarse). Error original de Excel: {msg_openpyxl}"
        ) from err_html


def cargar_disponibilidad(carpeta):
    """Concatena todos los reportes mensuales de disponibilidad de la
    carpeta en una única tabla, indexada por Fecha (diaria). Los archivos
    que no se puedan leer se saltan con un aviso, en vez de cortar toda la
    corrida."""
    archivos = _listar_archivos(carpeta, "disponibilidad")
    if not archivos:
        raise FileNotFoundError(
            f"No se encontraron archivos de disponibilidad en {carpeta}")

    piezas = []
    for archivo in archivos:
        try:
            df = _leer_hoja_excel(archivo, sheet_name="Sheet1")
        except Exception as err:
            print(
                f"  [ERROR] No se pudo leer {archivo.name}, se lo salta: {err}"
            )
            continue
        df = df.rename(columns={df.columns[0]: "Fecha"})
        df["Fecha"] = pd.to_datetime(df["Fecha"]).dt.normalize()
        piezas.append(df)

    if not piezas:
        raise ValueError(
            f"No se pudo leer ningún archivo válido de disponibilidad en {carpeta}"
        )

    df_disp = pd.concat(piezas, axis=0, ignore_index=True, sort=False)

    antes = len(df_disp)
    df_disp = df_disp.drop_duplicates(subset="Fecha", keep="last")
    if len(df_disp) < antes:
        print(
            f"[disponibilidad] Se descartaron {antes - len(df_disp)} filas con Fecha duplicada (se conservó la última)."
        )

    df_disp = df_disp.sort_values("Fecha").set_index("Fecha")
    print(
        f"[disponibilidad] {len(archivos)} archivo(s) cargados, {len(df_disp)} días, "
        f"rango {df_disp.index.min().date()} a {df_disp.index.max().date()}")
    return df_disp


def cargar_alarmas(carpeta):
    """Concatena todos los reportes semanales de alarmas de la carpeta en
    una única tabla, ordenada por fecha de activación. Los archivos que no
    se puedan leer se saltan con un aviso, en vez de cortar toda la
    corrida."""
    archivos = _listar_archivos(carpeta, "alarmas")
    if not archivos:
        raise FileNotFoundError(
            f"No se encontraron archivos de alarmas en {carpeta}")

    piezas = []
    for archivo in archivos:
        try:
            piezas.append(_leer_hoja_excel(archivo, sheet_name="Sheet1"))
        except Exception as err:
            print(
                f"  [ERROR] No se pudo leer {archivo.name}, se lo salta: {err}"
            )

    if not piezas:
        raise ValueError(
            f"No se pudo leer ningún archivo válido de alarmas en {carpeta}")

    df_alarmas = pd.concat(piezas, axis=0, ignore_index=True, sort=False)

    df_alarmas["Activados"] = pd.to_datetime(df_alarmas["Activados"])
    df_alarmas["Desactivación"] = pd.to_datetime(df_alarmas["Desactivación"])

    antes = len(df_alarmas)
    if {"ID", "hash"}.issubset(df_alarmas.columns):
        df_alarmas = df_alarmas.drop_duplicates(subset=["ID", "hash"],
                                                keep="first")
    else:
        df_alarmas = df_alarmas.drop_duplicates(keep="first")
    if len(df_alarmas) < antes:
        print(
            f"[alarmas] Se descartaron {antes - len(df_alarmas)} filas duplicadas (reportes semanales que se solapan)."
        )

    sin_fin = df_alarmas["Desactivación"].isna()
    if sin_fin.any():
        print(
            f"[alarmas] {int(sin_fin.sum())} alarma(s) sin fecha de desactivación registrada (se tratan como todavía activas)."
        )
        # No se usa pd.Timestamp.max: es un valor en resolución de
        # nanosegundos que algunas versiones de pandas no pueden asignar a
        # una columna que quedó en resolución de microsegundos ("Cannot
        # losslessly convert units"). Una fecha lejana fija evita el problema
        # y cumple la misma función (marcar la alarma como "todavía abierta").
        df_alarmas.loc[sin_fin, "Desactivación"] = FECHA_ALARMA_ABIERTA

    df_alarmas = df_alarmas.sort_values("Activados").reset_index(drop=True)
    print(
        f"[alarmas] {len(archivos)} archivo(s) cargados, {len(df_alarmas)} eventos, "
        f"rango {df_alarmas['Activados'].min()} a {df_alarmas['Activados'].max()}"
    )
    return df_alarmas


# =============================================================================
# 2. DETECCIÓN DE EPISODIOS DE SOBREESTIMACIÓN (AGRUPADO, NO PUNTO A PUNTO)
# =============================================================================
def detectar_episodios(mask, max_gap=MAX_GAP_EPISODIO):
    """A partir de una máscara booleana con índice de tiempo, devuelve una
    lista de (inicio, fin) para cada bloque contiguo de True, fusionando
    bloques separados por <= max_gap puntos (mismo criterio de
    rellenar_bloques que ya usás para las bandas de potencia)."""
    pos = np.flatnonzero(mask.to_numpy())
    if pos.size == 0:
        return []
    cortes = np.where(np.diff(pos) > max_gap + 1)[0] + 1
    episodios = []
    for bloque in np.split(pos, cortes):
        idx_bloque = mask.index[bloque[0]:bloque[-1] + 1]
        episodios.append((idx_bloque[0], idx_bloque[-1]))
    return episodios


# =============================================================================
# 3. CRUCE DE CADA EPISODIO CONTRA DISPONIBILIDAD Y ALARMAS
# =============================================================================
def inversores_con_baja_disponibilidad(inicio, fin, df_disp):
    fechas = pd.date_range(inicio.normalize(), fin.normalize(), freq="D")
    filas = df_disp.reindex(fechas)
    resultado = []
    for fecha, fila in filas.iterrows():
        bajos = fila[fila < 100].dropna()
        for col, val in bajos.items():
            nombre = col.replace(" - Availability (%)",
                                 "").replace(f"{NOMBRE_PLANTA} - ", "")
            resultado.append(f"{fecha.date()} {nombre}={val:.1f}%")
    return resultado


def alarmas_superpuestas(inicio, fin, df_alarmas):
    # Las alarmas sin fecha de desactivación registrada quedaron marcadas con
    # FECHA_ALARMA_ABIERTA (ver cargar_alarmas). Tratarlas como "activas para
    # siempre" hace que solapen con TODOS los episodios posteriores a su
    # inicio, lo que infla sin sentido esta columna (episodios tardíos
    # terminan acumulando docenas de alarmas "eternas"). En vez de eso: una
    # alarma sin fin conocido solo se cuenta como relevante para este
    # episodio si arrancó dentro de la ventana [inicio, fin] del episodio.
    tiene_fin = df_alarmas["Desactivación"] < FECHA_ALARMA_ABIERTA
    solapa_normal = (tiene_fin
                     & (df_alarmas["Activados"] <= fin)
                     & (df_alarmas["Desactivación"] >= inicio))
    solapa_abierta = ((~tiene_fin)
                      & (df_alarmas["Activados"] >= inicio)
                      & (df_alarmas["Activados"] <= fin))
    filas = df_alarmas.loc[solapa_normal | solapa_abierta]
    resultado = []
    for _, fila in filas.iterrows():
        fin_str = ("sigue activa" if fila["Desactivación"]
                   >= FECHA_ALARMA_ABIERTA else str(fila["Desactivación"]))
        resultado.append(f"{fila['Elemento']} | {fila['Nombre Alarma']} | "
                         f"{fila['Activados']} -> {fin_str}")
    return resultado


# =============================================================================
# 3bis. PROCESAMIENTO DE UN CRITERIO COMPLETO (BÚSQUEDA DE EPISODIOS + CRUCE)
# =============================================================================
def procesar_criterio(nombre_criterio, mask_candidatos, pac_filtrada,
                      pot_filtrada, df_disp, df_alarmas, ruta_salida):
    """Corre todo el pipeline (detección de episodios + cruce con
    disponibilidad/alarmas + resumen) para una máscara de candidatos dada,
    y guarda el resultado en `ruta_salida`. Se separó de main() para poder
    correr el mismo análisis con más de un criterio (brecha vs. absoluto)
    sin duplicar la lógica."""
    print(f"\n### Criterio: {nombre_criterio} ###")
    print(
        f"Registros candidatos: {int(mask_candidatos.sum())} de {len(mask_candidatos)}"
    )

    episodios = detectar_episodios(mask_candidatos, max_gap=MAX_GAP_EPISODIO)
    print(f"Agrupados en {len(episodios)} episodio(s) contiguo(s).")

    filas_resumen = []
    for inicio, fin in episodios:
        ventana_modelo = pac_filtrada.loc[inicio:fin]
        ventana_medida = pot_filtrada.loc[inicio:fin]
        brecha = ventana_modelo - ventana_medida

        # El timestamp de cada punto de la grilla etiqueta el FIN del
        # intervalo de PX_MIN minutos que agrega (label='right',
        # closed='right'), así que la ventana real de tiempo que cubre el
        # episodio es [inicio - PX_MIN, fin], no [inicio, fin]: el primer
        # punto ya representa datos de los PX_MIN minutos ANTERIORES a su
        # propio timestamp. Sin este corrimiento, una alarma que arrancó (o
        # terminó) dentro de esos primeros PX_MIN minutos del episodio, pero
        # antes del timestamp "inicio", se perdería en el cruce.
        inicio_real = inicio - pd.Timedelta(minutes=PX_MIN)

        inv_bajos = inversores_con_baja_disponibilidad(inicio_real, fin,
                                                       df_disp)
        alarmas = alarmas_superpuestas(inicio_real, fin, df_alarmas)

        filas_resumen.append({
            "inicio":
            inicio,
            "fin":
            fin,
            "duracion_min": (fin - inicio).total_seconds() / 60.0 + PX_MIN,
            "n_puntos":
            len(ventana_modelo),
            "P_modelo_max_kW":
            ventana_modelo.max(),
            "P_medida_min_kW":
            ventana_medida.min(),
            "brecha_max_kW":
            brecha.max(),
            "brecha_media_kW":
            brecha.mean(),
            "inversores_baja_disponibilidad":
            "; ".join(inv_bajos) if inv_bajos else "(ninguno)",
            "alarmas_superpuestas":
            "; ".join(alarmas) if alarmas else "(ninguna)",
        })

    df_resumen = pd.DataFrame(filas_resumen,
                              columns=[
                                  "inicio",
                                  "fin",
                                  "duracion_min",
                                  "n_puntos",
                                  "P_modelo_max_kW",
                                  "P_medida_min_kW",
                                  "brecha_max_kW",
                                  "brecha_media_kW",
                                  "inversores_baja_disponibilidad",
                                  "alarmas_superpuestas",
                              ])
    df_resumen["explicado"] = (
        (df_resumen["inversores_baja_disponibilidad"] != "(ninguno)")
        | (df_resumen["alarmas_superpuestas"] != "(ninguna)"))

    n_expl = int(df_resumen["explicado"].sum())
    n_total = len(df_resumen)
    print(
        f"Episodios con alguna explicación documentada (disponibilidad y/o alarma): "
        f"{n_expl} de {n_total}" +
        (f" ({100.0 * n_expl / n_total:.1f} %)" if n_total else ""))

    df_resumen.to_csv(ruta_salida, index=False)
    print(f"Tabla guardada en {ruta_salida}")

    return episodios, df_resumen


# =============================================================================
# 3ter. GRÁFICO: DISPERSIÓN P MEDIDA VS. P MODELO, CANDIDATOS COLOREADOS
# =============================================================================
def graficar_comparacion(pac_filtrada,
                         pot_filtrada,
                         mask_candidatos,
                         episodios,
                         explicado_lista,
                         titulo,
                         ruta_figura=None):
    """Scatter de P medida vs. P modelo con TODOS los puntos sincronizados
    de fondo en gris, y los puntos candidatos (los que efectivamente
    cumplen `mask_candidatos`, punto a punto) resaltados en dos colores
    según si el episodio al que pertenecen quedó 'explicado' (naranja) o
    'no explicado' (rojo). Sirve para ver, de un vistazo, dónde se ubican
    los casos sin explicación documentada respecto de la nube de datos
    normal y de la diagonal 1:1.

    Importante: se colorea solo el subconjunto de cada ventana [inicio,fin]
    que de verdad cumple `mask_candidatos`, NO la ventana completa. Un
    episodio puede abarcar algún punto "puente" que no cumple el criterio
    por sí solo (queda incluido porque MAX_GAP_EPISODIO fusiona ráfagas de
    candidatos separadas por huecos cortos en un solo episodio); ese punto
    puente no se resalta, para que el color del gráfico refleje fielmente
    el criterio (si no, aparecerían puntos "candidatos" por debajo de la
    diagonal en el criterio de brecha, o con modelo < 9900 kW en el
    absoluto, que en realidad no cumplen la condición)."""
    plt.rcParams.update({
        'font.size': 13,
        'axes.labelsize': 15,
        'xtick.labelsize': 13,
        'ytick.labelsize': 13,
        'legend.fontsize': 13,
    })
    categoria = pd.Series("no candidato", index=pac_filtrada.index)
    for (inicio, fin), explicado in zip(episodios, explicado_lista):
        ventana_mask = mask_candidatos.loc[inicio:fin]
        idx_candidatos_ventana = ventana_mask.index[ventana_mask]
        categoria.loc[
            idx_candidatos_ventana] = "explicado" if explicado else "no explicado"

    estilos = {
        "no candidato": dict(color="lightgray", s=6, alpha=0.25, zorder=1),
        "explicado": dict(color="tab:orange", s=18, alpha=0.85, zorder=2),
        "no explicado": dict(color="tab:red", s=18, alpha=0.85, zorder=3),
    }

    fig, ax = plt.subplots(figsize=(10, 6))
    for cat, estilo in estilos.items():
        sel = categoria == cat
        n = int(sel.sum())
        if n == 0:
            continue
        ax.scatter(
            pot_filtrada.loc[sel],
            pac_filtrada.loc[sel],
            label=f"{cat} ({n})",
            **estilo,
        )

    lim_max = max(pot_filtrada.max(), pac_filtrada.max())
    ax.plot([0, lim_max], [0, lim_max],
            color="black",
            linestyle="--",
            linewidth=1,
            label="1:1")
    ax.set_xlabel("P medida [kW]")
    ax.set_ylabel("P modelo [kW]")
    # ax.set_title(titulo)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if ruta_figura:
        fig.savefig(ruta_figura, dpi=150, transparent=True)
        print(f"Figura guardada en {ruta_figura}")

    plt.show()


COLUMNA_SETPOINT = f"{NOMBRE_PLANTA} - PPC - SET POINT ACTUAL POTENCIA ACTIVA (kW)"
MARGEN_SETPOINT_KW = 100.0  # tolerancia: no cuenta como "supera setpoint" si el


# exceso del modelo es menor a este margen (ruido/redondeo)
def _a_numerico(serie):
    """Los reportes de la empresa a veces exportan los números como texto con
    coma de miles (ej. "10,000.00") en vez de como valor numérico real -el
    mismo problema de formato que ya vimos en el archivo de alarmas-. Si la
    serie ya es numérica no se toca; si no, se le saca la coma y se
    convierte con to_numeric (lo que no se pueda parsear queda NaN en vez
    de cortar todo el script)."""
    if pd.api.types.is_numeric_dtype(serie):
        return serie
    return pd.to_numeric(serie.astype(str).str.replace(",", "", regex=False),
                         errors="coerce")


def cargar_informe_semanal(carpeta, columna_setpoint=COLUMNA_SETPOINT):
    """Concatena todos los 'Informe semanal' de la carpeta y devuelve la
    serie de setpoint de PPC ya resampleada a la grilla de PX_MIN minutos
    (misma convención label='right', closed='right' que temp/pot), para
    que quede directamente comparable con pac_filtrada."""
    archivos = _listar_archivos(carpeta, "informe")
    if not archivos:
        raise FileNotFoundError(
            f"No se encontraron archivos de informe semanal en {carpeta}")

    piezas = []
    for archivo in archivos:
        try:
            df = _leer_hoja_excel(archivo, sheet_name="Sheet1")
        except Exception as err:
            print(
                f"  [ERROR] No se pudo leer {archivo.name}, se lo salta: {err}"
            )
            continue
        if columna_setpoint not in df.columns:
            print(
                f"  [aviso] {archivo.name} no tiene la columna '{columna_setpoint}', se lo salta."
            )
            continue
        df = df[["Fecha", columna_setpoint
                 ]].rename(columns={columna_setpoint: "setpoint_kW"})
        df["Fecha"] = pd.to_datetime(df["Fecha"], dayfirst=True)
        df["setpoint_kW"] = _a_numerico(df["setpoint_kW"])
        piezas.append(df)

    if not piezas:
        raise ValueError(
            f"No se pudo leer ningún archivo válido de informe semanal en {carpeta}"
        )

    df_set = pd.concat(piezas, axis=0, ignore_index=True, sort=False)
    antes = len(df_set)
    df_set = df_set.drop_duplicates(subset="Fecha", keep="last")
    if len(df_set) < antes:
        print(
            f"[informe semanal] Se descartaron {antes - len(df_set)} filas con Fecha duplicada "
            f"(reportes semanales que se solapan).")

    df_set = df_set.sort_values("Fecha").set_index("Fecha")
    serie_nativa = df_set["setpoint_kW"]
    print(
        f"[informe semanal] {len(archivos)} archivo(s) cargados, {len(serie_nativa)} puntos nativos, "
        f"rango {serie_nativa.index.min()} a {serie_nativa.index.max()}")

    return serie_nativa.resample(f"{PX_MIN:.0f}min",
                                 label="right",
                                 closed="right").mean()


def modelo_supera_setpoint(inicio,
                           fin,
                           pac_filtrada,
                           setpoint_10min,
                           margen_kw=MARGEN_SETPOINT_KW):
    """Compara, punto a punto dentro de [inicio, fin], la potencia del
    MODELO contra el setpoint de PPC vigente en ese mismo punto de grilla
    (acá no hace falta el corrimiento 'inicio_real' que se usa para
    alarmas/disponibilidad: el setpoint ya está resampleado con la misma
    convención label='right' que pac_filtrada, así que ambos valores
    describen el mismo intervalo de PX_MIN minutos).

    Si el modelo predice más potencia de la que la planta tenía autorizado
    exportar, ese exceso alcanza para explicar la sobreestimación del
    episodio sin que haga falta ninguna alarma: el techo no era la P_max
    de la planta sino una orden de despacho. Devuelve una lista de strings
    (uno por punto con excedente), vacía si el modelo nunca superó el
    setpoint en la ventana."""
    ventana_modelo = pac_filtrada.loc[inicio:fin]
    ventana_setpoint = setpoint_10min.reindex(ventana_modelo.index)
    excede = (ventana_modelo > (ventana_setpoint + margen_kw)).fillna(False)
    return [
        f"{t} modelo={ventana_modelo.loc[t]:.0f}kW > setpoint={ventana_setpoint.loc[t]:.0f}kW"
        for t in ventana_modelo.index[excede]
    ]


def procesar_criterio(nombre_criterio,
                      mask_candidatos,
                      pac_filtrada,
                      pot_filtrada,
                      df_disp,
                      df_alarmas,
                      ruta_salida,
                      setpoint_10min=None,
                      margen_setpoint_kw=MARGEN_SETPOINT_KW):
    print(f"\n### Criterio: {nombre_criterio} ###")
    print(
        f"Registros candidatos: {int(mask_candidatos.sum())} de {len(mask_candidatos)}"
    )

    episodios = detectar_episodios(mask_candidatos, max_gap=MAX_GAP_EPISODIO)
    print(f"Agrupados en {len(episodios)} episodio(s) contiguo(s).")

    filas_resumen = []
    for inicio, fin in episodios:
        ventana_modelo = pac_filtrada.loc[inicio:fin]
        ventana_medida = pot_filtrada.loc[inicio:fin]
        brecha = ventana_modelo - ventana_medida

        inicio_real = inicio - pd.Timedelta(minutes=PX_MIN)

        inv_bajos = inversores_con_baja_disponibilidad(inicio_real, fin,
                                                       df_disp)
        alarmas = alarmas_superpuestas(inicio_real, fin, df_alarmas)
        if setpoint_10min is not None:
            supera_setpoint = modelo_supera_setpoint(inicio, fin, pac_filtrada,
                                                     setpoint_10min,
                                                     margen_setpoint_kw)
        else:
            supera_setpoint = []

        filas_resumen.append({
            "inicio":
            inicio,
            "fin":
            fin,
            "duracion_min": (fin - inicio).total_seconds() / 60.0 + PX_MIN,
            "n_puntos":
            len(ventana_modelo),
            "P_modelo_max_kW":
            ventana_modelo.max(),
            "P_medida_min_kW":
            ventana_medida.min(),
            "brecha_max_kW":
            brecha.max(),
            "brecha_media_kW":
            brecha.mean(),
            "inversores_baja_disponibilidad":
            "; ".join(inv_bajos) if inv_bajos else "(ninguno)",
            "alarmas_superpuestas":
            "; ".join(alarmas) if alarmas else "(ninguna)",
            "supera_setpoint":
            "; ".join(supera_setpoint) if supera_setpoint else "(no)",
        })

    df_resumen = pd.DataFrame(filas_resumen,
                              columns=[
                                  "inicio",
                                  "fin",
                                  "duracion_min",
                                  "n_puntos",
                                  "P_modelo_max_kW",
                                  "P_medida_min_kW",
                                  "brecha_max_kW",
                                  "brecha_media_kW",
                                  "inversores_baja_disponibilidad",
                                  "alarmas_superpuestas",
                                  "supera_setpoint",
                              ])
    df_resumen["explicado"] = (
        (df_resumen["inversores_baja_disponibilidad"] != "(ninguno)")
        | (df_resumen["alarmas_superpuestas"] != "(ninguna)")
        | (df_resumen["supera_setpoint"] != "(no)"))

    n_expl = int(df_resumen["explicado"].sum())
    n_total = len(df_resumen)
    print(
        f"Episodios con alguna explicación documentada (disponibilidad, alarma y/o setpoint): "
        f"{n_expl} de {n_total}" +
        (f" ({100.0 * n_expl / n_total:.1f} %)" if n_total else ""))

    df_resumen.to_csv(ruta_salida, index=False)
    print(f"Tabla guardada en {ruta_salida}")

    return episodios, df_resumen


def porcentaje_grupo_supera_setpoint(pac_filtrada,
                                     mask_grupo,
                                     setpoint_10min,
                                     margen_kw=MARGEN_SETPOINT_KW,
                                     etiqueta="grupo"):
    """Igual que porcentaje_grupo_con_alarma pero para la limitación por
    consigna de PPC: qué porcentaje de los puntos del grupo tenía el
    modelo por encima del setpoint EN ESE MISMO PUNTO (no hace falta
    ventana desplazada: setpoint_10min ya está en la misma grilla que
    pac_filtrada). Llamala con mask_brecha y con ~mask_brecha para
    comparar candidatos vs. no candidatos en la misma unidad (por punto)."""
    idx_grupo = pac_filtrada.index[mask_grupo]
    if len(idx_grupo) == 0:
        print(
            f"[control setpoint] No hay puntos en el grupo '{etiqueta}' para evaluar."
        )
        return 0.0

    setpoint_alineado = setpoint_10min.reindex(idx_grupo)
    supera = (pac_filtrada.loc[idx_grupo]
              > (setpoint_alineado + margen_kw)).fillna(False)

    n_total = len(idx_grupo)
    n_supera = int(supera.sum())
    pct = 100.0 * n_supera / n_total if n_total else 0.0
    print(
        f"[control setpoint] {etiqueta} con modelo > setpoint (+{margen_kw:.0f} kW): "
        f"{n_supera} de {n_total} ({pct:.1f} %)")
    return pct


def main():
    if CARPETA_DISPONIBILIDAD is None or CARPETA_ALARMAS is None:
        raise ValueError(
            "Completá CARPETA_DISPONIBILIDAD y CARPETA_ALARMAS al principio del script "
            "con las rutas reales antes de correrlo.")

    df_disp = cargar_disponibilidad(CARPETA_DISPONIBILIDAD)
    df_alarmas = cargar_alarmas(CARPETA_ALARMAS)

    # Filtro de alarmas "graves": solo las atadas a pérdida de producción de
    # un inversor. "Potencia Pico" es un valor FIJO por inversor (su
    # potencia nominal/de placa -en la planta solo hay dos valores
    # distintos, uno por "tamaño" de inversor-) y vale 0 para cualquier
    # alarma que NO sea de un inversor (trackers, tableros LV, CCTV,
    # Tecsystem). Por eso Potencia Pico > 0 identifica las alarmas de un
    # elemento que realmente produce potencia, sin depender del texto
    # exacto de "Nombre Alarma" (que puede variar entre archivos
    # semanales). Ver docstring del módulo para el detalle de por qué esto
    # importa (cambia el signo de la asociación candidatos vs. no
    # candidatos). Se usa PARA AMBOS criterios (brecha y absoluto), para
    # que la comparación entre ellos sea consistente.
    df_alarmas_graves = df_alarmas[df_alarmas["Potencia Pico"] >
                                   0].reset_index(drop=True)
    print(
        f"[alarmas] {len(df_alarmas_graves)} de {len(df_alarmas)} alarmas son "
        f"'graves' (atadas a un inversor, Potencia Pico > 0) "
        f"({100 * len(df_alarmas_graves) / len(df_alarmas):.1f} %)")

    # =============================================================================
    # 4. CARGA Y SINCRONIZACIÓN (igual que en los otros scripts, ver Secciones 1-3
    #    de planta_completa_ajuste_cuadratico.py)
    # =============================================================================
    ruta_ghi_ct1 = rutas.DATOS_PROCESADOS / "GHI_filtrada_completada_CT1.csv"
    ruta_ghi_ct2 = rutas.DATOS_PROCESADOS / "GHI_filtrada_completada_CT2.csv"
    ruta_temp = rutas.TEMPERATURAS
    ruta_potencia = rutas.DATOS_PROCESADOS / "potencia_activa_exportada.csv"
    ruta_eliminados = rutas.DATOS_PROCESADOS / "eliminados_bandas_v3.csv"

    df_eliminados = pd.read_csv(ruta_eliminados, index_col=0)
    idx_eliminados = pd.to_datetime(df_eliminados.index)

    # GHI: ya viene en la grilla final de 10 min (CT1/CT2 con huecos
    # rellenados por LCIM), así que NO se remuestrea acá (igual que en
    # diagnostico_puntos_subestimados.py).
    ghi_ct1_df = pd.read_csv(ruta_ghi_ct1, index_col=0)
    ghi_ct1_df.index = pd.to_datetime(ghi_ct1_df.index)
    nombre_col_ghi = ghi_ct1_df.columns[0]
    ghi_ct1 = ghi_ct1_df.iloc[:, 0]

    ghi_ct2_df = pd.read_csv(ruta_ghi_ct2, index_col=0)
    ghi_ct2_df.index = pd.to_datetime(ghi_ct2_df.index)
    ghi_ct2 = ghi_ct2_df.iloc[:, 0]

    idx_ghi_comun = ghi_ct1.index.intersection(ghi_ct2.index)
    ghi = (ghi_ct1.loc[idx_ghi_comun] + ghi_ct2.loc[idx_ghi_comun]) / 2.0
    ghi.name = nombre_col_ghi

    # Temperatura: sigue siendo nativa de 5 min -> se promedia CT1/CT2 y
    # RECIÉN DESPUÉS se remuestrea a 10 min, para quedar en la misma grilla
    # que el GHI final.
    df_temp = pd.read_csv(ruta_temp, index_col=0)
    df_temp.index = pd.to_datetime(df_temp.index)
    col_temp_ct1 = f"{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)"
    col_temp_ct2 = f"{NOMBRE_PLANTA} - Meteo CT2 - METEO TEMPERATURA AMBIENTE (ºC)"
    temp = df_temp[[col_temp_ct1, col_temp_ct2]].mean(axis=1)
    temp = temp.resample('10min', label='right', closed='right').mean()
    temp.name = "Temp_promedio_CT1_CT2"

    idx_comun = ghi.index.intersection(temp.index)
    ghi = ghi.loc[idx_comun]
    temp = temp.loc[idx_comun]

    # Potencia medida: nativa de 5 min. Se descartan primero los puntos
    # "clavados" (bandas ya identificadas en eliminados_bandas_v3.csv) y
    # RECIÉN DESPUÉS se remuestrea a 10 min, para que el promedio de cada
    # bloque de 10 min no quede contaminado por la parte del intervalo que
    # ya se sabe que es basura.
    df_pot = pd.read_csv(ruta_potencia, index_col=0)
    df_pot.index = pd.to_datetime(df_pot.index)
    df_pot = df_pot.drop(labels=idx_eliminados, errors="ignore")
    pot = df_pot[
        f"{NOMBRE_PLANTA} - Meter Satec PPC - POTENCIA ACTIVA EXPORTADA (kW)"]
    pot = pot.resample('10min', label='right', closed='right').mean()

    ghi_input = ghi.to_frame() if isinstance(ghi, pd.Series) else ghi
    df_res_planta = planta_completa(ghi_input, temp.squeeze())

    pac = (df_res_planta["P_Neta_W"] / 1000.0).squeeze()  # [kW]
    pot = pot.squeeze()

    idx_sincro = pot.index.intersection(pac.index)
    df_sincro = pd.concat(
        {
            "pot": pot.loc[idx_sincro],
            "pac": pac.loc[idx_sincro]
        }, axis=1).dropna()

    pot_filtrada = df_sincro["pot"]
    pac_filtrada = df_sincro[
        "pac"]  # modelo SIN ajustar: es lo que se diagnostica acá

    # =============================================================================
    # 5. DETECCIÓN DE EPISODIOS DE SOBREESTIMACIÓN EXAGERADA (DOS CRITERIOS)
    # =============================================================================
    # Se corren y comparan dos criterios de selección de candidatos:
    #  - "brecha": (modelo - medida) >= UMBRAL_BRECHA_KW. El que ya se venía
    #    usando, pensado para evitar el desajuste rutinario cerca del techo.
    #  - "absoluto": modelo >= UMBRAL_CLIPPING_KW y medida por debajo de eso.
    #    Es el criterio que se había pedido originalmente ("modelo > 9900kW y
    #    la medida es menor a eso"). Se había dejado de lado por el archivo
    #    de 60 MB que generaba, pero esa explosión de tamaño resultó ser el
    #    bug de las alarmas "eternas" (ver alarmas_superpuestas), ya
    #    corregido -así que ahora tiene sentido volver a mirarlo.
    brecha_kw = pac_filtrada - pot_filtrada
    mask_brecha = brecha_kw >= UMBRAL_BRECHA_KW
    mask_absoluto = (pac_filtrada >= UMBRAL_CLIPPING_KW) & (
        pot_filtrada < UMBRAL_CLIPPING_KW)
    setpoint_10min = cargar_informe_semanal(
        CARPETA_ALARMAS)  # misma carpeta que alarmas

    porcentaje_grupo_supera_setpoint(pac_filtrada,
                                     mask_brecha,
                                     setpoint_10min,
                                     etiqueta="Candidatos")
    porcentaje_grupo_supera_setpoint(pac_filtrada,
                                     ~mask_brecha,
                                     setpoint_10min,
                                     etiqueta="No candidatos")

    # Única corrida de procesar_criterio por criterio, con las 3 causas
    # (disponibilidad + alarma + setpoint). Antes había una segunda tanda de
    # llamadas más abajo (sección 6 vieja) que volvía a correr esto mismo SIN
    # setpoint_10min y pisaba estos resultados -por eso el gráfico y la tabla
    # final no reflejaban la causa de setpoint-. Se saca esa duplicación: todo
    # lo que sigue reusa episodios_brecha/df_resumen_brecha y
    # episodios_absoluto/df_resumen_absoluto calculados acá.
    episodios_brecha, df_resumen_brecha = procesar_criterio(
        f"brecha >= {UMBRAL_BRECHA_KW:.0f} kW (el que ya se venía usando)",
        mask_brecha,
        pac_filtrada,
        pot_filtrada,
        df_disp,
        df_alarmas_graves,
        RUTA_SALIDA_BRECHA,
        setpoint_10min=setpoint_10min)

    episodios_absoluto, df_resumen_absoluto = procesar_criterio(
        f"absoluto: modelo >= {UMBRAL_CLIPPING_KW:.0f} kW y medida < {UMBRAL_CLIPPING_KW:.0f} kW (el original)",
        mask_absoluto,
        pac_filtrada,
        pot_filtrada,
        df_disp,
        df_alarmas_graves,
        RUTA_SALIDA_ABSOLUTO,
        setpoint_10min=setpoint_10min)

    # =============================================================================
    # 5bis. GRUPO DE CONTROL: candidatos vs. no candidatos, misma unidad (puntos)
    # =============================================================================
    print("\n=======================================================")
    print("GRUPO DE CONTROL: ¿tener una alarma 'grave' (Potencia Pico > 0)")
    print("es algo distintivo de los episodios de sobreestimación, o es")
    print("tan común en el resto de los datos que no dice mucho por sí solo?")
    print("=======================================================")
    porcentaje_grupo_con_alarma(pac_filtrada,
                                ~mask_brecha,
                                df_alarmas_graves,
                                etiqueta="No candidatos")
    porcentaje_grupo_con_alarma(pac_filtrada,
                                mask_brecha,
                                df_alarmas_graves,
                                etiqueta="Candidatos")

    # =============================================================================
    # 6. RESUMEN A NIVEL EPISODIO Y HISTOGRAMAS DE DISPONIBILIDAD
    # =============================================================================
    # (Ya no se vuelve a llamar procesar_criterio acá: se reusan los
    # df_resumen_* de la sección 5, que ya tienen las 3 causas cruzadas.)
    pct_candidatos_con_alarma_episodios = (
        df_resumen_brecha["alarmas_superpuestas"] != "(ninguna)").mean() * 100
    print(f"Candidatos (EPISODIOS de brecha, no puntos) con alguna alarma: "
          f"{pct_candidatos_con_alarma_episodios:.1f} %")

    graficar_histogramas_disponibilidad(pac_filtrada, mask_brecha, df_disp)
    plt.show()

    print("\n=======================================================")
    print("COMPARACIÓN ENTRE LOS DOS CRITERIOS (con setpoint incluido)")
    print("=======================================================")
    print(
        f"{'criterio':<10} {'candidatos':>11} {'episodios':>10} {'explicados':>11} {'% explicado':>12}"
    )
    for nombre, mask, df_r in [
        ("brecha", mask_brecha, df_resumen_brecha),
        ("absoluto", mask_absoluto, df_resumen_absoluto),
    ]:
        n_tot = len(df_r)
        n_expl = int(df_r["explicado"].sum()) if n_tot else 0
        pct = 100.0 * n_expl / n_tot if n_tot else 0.0
        print(
            f"{nombre:<10} {int(mask.sum()):>11} {n_tot:>10} {n_expl:>11} {pct:>11.1f}%"
        )

    # =============================================================================
    # 7. DISPERSIÓN P MEDIDA VS. P MODELO, RESALTANDO EXPLICADOS / NO EXPLICADOS
    # =============================================================================
    graficar_comparacion(
        pac_filtrada,
        pot_filtrada,
        mask_brecha,
        episodios_brecha,
        df_resumen_brecha["explicado"].tolist(),
        titulo=f"Criterio brecha (>= {UMBRAL_BRECHA_KW:.0f} kW)",
        ruta_figura=RUTA_FIGURA_BRECHA,
    )
    graficar_comparacion(
        pac_filtrada,
        pot_filtrada,
        mask_absoluto,
        episodios_absoluto,
        df_resumen_absoluto["explicado"].tolist(),
        titulo=f"Criterio absoluto (modelo >= {UMBRAL_CLIPPING_KW:.0f} kW)",
        ruta_figura=RUTA_FIGURA_ABSOLUTO,
    )


if __name__ == "__main__":
    main()
