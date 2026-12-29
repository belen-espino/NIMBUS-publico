"""
Herramienta EXPLORATORIA (no forma parte del pipeline de calibración) para
investigar instantes puntuales donde el modelo final (ajuste cuadrático
aplicado) SUBESTIMA la potencia medida, algo que no debería pasar según los
argumentos de sesgo conocidos (que predicen sobreestimación, no lo
contrario).

Para cada instante sospechoso (identificados a mano con el hover del
scatter interactivo de la Sección 3bis, más abajo), este script:

  1. Junta en una tabla todos los insumos crudos relevantes en ese instante:
     GHI de CT1 y CT2 por separado (no solo el promedio), temperatura de
     CT1 y CT2 por separado, GTI modelada, GTI MEDIDA de forma independiente
     (la serie en plano del panel que no se usa para calibrar, solo como
     chequeo cruzado puntual -> acá no hay riesgo de circularidad porque no
     se ajusta ningún parámetro con ella), potencia modelada sin y con
     ajuste, potencia medida, y el error resultante.
  2. Calcula la posición solar (azimut, altura, cenit) en cada instante.
  3. Dibuja el diagrama solar (azimut vs. altura, coloreado por índice de
     claridad Kt) de TODO el período disponible, y superpone estos puntos
     sospechosos encima, para ver si se agrupan en alguna zona particular
     del diagrama (indicio de una sombra fija de algún obstáculo, por
     ejemplo) en vez de estar dispersos al azar. Se generan tres versiones
     -CT1 sola, CT2 sola, y el promedio con relleno cruzado- para comparar
     si el patrón se ve igual en ambos sensores o no.

Nota: si el patrón de horarios de los puntos sospechosos se mantiene
parecido a lo largo de distintos meses/estaciones (como parece a simple
vista: la mayoría cae en 08:45-09:55 o en 14:20-16:40), eso ya es un indicio
de un obstáculo FIJO (el azimut solar a una hora de reloj dada varía poco
en el año, aunque la altura sí cambia con la estación) más que de un evento
meteorológico aleatorio.

== CAMBIO DE GRILLA TEMPORAL: 5 MIN -> 10 MIN ==================================
El GHI final (CT1/CT2 con los huecos rellenados con la serie satelital LCIM,
que es 10 minutal) quedó en una grilla de 10 minutos, con el timestamp de
cada punto etiquetando el FIN del intervalo que agrega (label='right',
closed='right') -misma convención que ya tenían todas tus series-. Eso
obliga a varios ajustes respecto de la versión anterior (5 minutal):

  - PX_MIN pasa de 5.0 a 10.0.
  - Potencia y temperatura (que siguen siendo nativamente 5 minutales) se
    remuestrean (promedio) a la misma grilla de 10 min ANTES de cruzarlas
    con el GHI. Los puntos "clavados" en ~1000/~2000 kW que ya identificaste
    y filtraste en la grilla vieja de 5 min (eliminados_bandas_v2.csv) se
    siguen descartando ANTES de remuestrear la potencia, para que no
    contaminen el promedio de 10 min del bloque al que pertenecían.
  - Como el timestamp representa el FIN del intervalo, el punto medio real
    de cada intervalo de 10 min es (timestamp - PX_MIN/2), no
    (timestamp + PX_MIN/2) como estaba antes. Esto afectaba tanto a
    diagrama_solar (que evalúa la posición solar "representativa" de cada
    intervalo agregado) como, antes, a calcular_posicion_solar. Para los
    puntos sospechosos, que son instantes puntuales anotados a mano (no
    intervalos agregados), calcular_posicion_solar ahora evalúa la posición
    solar EXACTA en ese instante, sin ningún corrimiento -no corresponde
    aplicarles la corrección de punto medio, que es un concepto que solo
    tiene sentido para datos ya agregados en intervalos-.
  - Los horarios anotados a mano (p. ej. "16:05") no necesariamente caen
    justo en un múltiplo de 10 minutos. Como el timestamp de la grilla
    etiqueta el FIN del intervalo, el instante anotado queda DENTRO del
    intervalo (t-10min, t] cuyo t es el primer múltiplo de 10 min IGUAL O
    POSTERIOR a ese horario -por eso ahora se redondea hacia ARRIBA (ceil),
    no al más cercano: un "nearest" asignaría mal (al azar, según el
    desempate interno de pandas) los casos que caen justo a mitad de camino
    entre dos timestamps de la grilla (p. ej. minuto 35, a 5 min tanto de
    :30 como de :40)-.

== NUEVO: GRÁFICO INTERACTIVO PARA RESELECCIONAR LOS PUNTOS SOSPECHOSOS =========
Sección 3bis agrega un scatter interactivo (Plotly) de error vs. tiempo, con
hover mostrando fecha/hora y las variables clave, para volver a identificar
a mano los instantes que subestiman -reemplaza el paso manual que antes se
hacía con comparacion_medida_vs_modelo_interactivo.py-, ahora que los datos
están remuestreados a 10 minutos y los puntos sospechosos viejos (elegidos
sobre la grilla de 5 min) ya no son necesariamente los mismos.

Requiere: pip install pvlib plotly
"""
import sys
from pathlib import Path

sys.path.insert(0,
                str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import numpy as np
import pandas as pd
import pvlib
import plotly.express as px
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.patches import Rectangle

from modelo_planta.planta_completa import planta_completa
from modelo_planta.planta_completa_ajuste_cuadratico import aplicar_ajuste_cuadratico, PMAX_KW
from config import LATdeg, LONdeg, alt

# =============================================================================
# 0. CONFIGURACIÓN GENERAL
# =============================================================================
ALT_M = alt
GMT = "Etc/GMT+3"  # Uruguay (el signo de "Etc/GMT+3" está invertido por
# convención POSIX: representa UTC-3, que es correcto acá)
PX_MIN = 10.0  # paso temporal de la serie [min] (antes 5.0, ver nota arriba)
I0 = 1361.0  # constante solar [W/m2]

# Mostrar el scatter interactivo de la Sección 3bis para reseleccionar
# puntos sospechosos. Poné esto en False una vez que ya terminaste de
# reseleccionar y solo querés correr el diagnóstico de la lista actual de
# PUNTOS_SOSPECHOSOS_STR.
MOSTRAR_SELECCION_INTERACTIVA = True

# Lista de instantes sospechosos (subestimación no explicada), identificados
# a mano con el hover del scatter interactivo de la Sección 3bis. Esta es la
# reselección hecha sobre los datos ya remuestreados a 10 min.
# OJO: la línea marcada abajo ("2025-01-20 18:00") es una lectura dudosa de
# la anotación a mano (se veía como "18:.08"/"18:08", pero el resto de la
# lista está toda en la grilla de :00/:40/:50, así que asumí 18:00) -
# confirmame si es otro horario.
PUNTOS_SOSPECHOSOS_STR = [
    "2025-02-28 17:50",
    "2024-02-26 17:40",
    "2023-11-27 17:40",
    "2023-11-27 18:00",
    # "2024-02-29 08:00",
    "2025-01-19 07:50",
    "2025-01-20 18:00",  # dudoso, ver nota arriba
    "2024-02-26 17:50",
    "2024-11-06 07:50",
    # "2025-02-11 18:50",
    "2024-02-26 18:00",
    "2024-01-06 18:50",
    "2024-02-09 08:00",
    "2023-08-13 09:10"
]

PUNTOS_DERECHA_STR = [
    "2024-03-08 16:50", "2024-03-08 17:00", "2024-03-08 16:40",
    "2023-10-23 17:00", "2023-10-23 16:50"
]

# Zonas donde se detectó sombreado real al filtrar los datos (rectángulos en
# el espacio azimut-altura solar), para superponerlas como referencia visual
# en el diagrama solar de CT2 y ver si los puntos sospechosos caen cerca.
# OJO: tu convención de azimut al detectar el sombreado está invertida
# (espejada) respecto de la que usa este diagrama (azimut de pvlib, 0° =
# norte, creciendo en sentido horario, con el rango envuelto a
# [-180,180]). Por eso los valores de abajo son el negativo de los que me
# pasaste (65 a 72 -> -72 a -65; 80 a 100 -> -100 a -80): así caen del
# mismo lado donde se ve la banda oscura real en tu gráfico (azimut
# negativo, hacia el oeste-noroeste, coherente con sombras en horas de la
# tarde).
ZONAS_SOMBRA_CT2 = [
    {
        "azimut_min": -72,
        "azimut_max": -65,
        "altura_max": 65,
        "label": "sombra detectada (banda 1)"
    },
    {
        "azimut_min": -100,
        "azimut_max": -80,
        "altura_max": 35,
        "label": "sombra detectada (banda 2)"
    },
]

# Tolerancia para emparejar CT1/CT2 (que siguen en su resolución nativa de 5
# min) con la grilla de 10 min de idx_limpio. Como cada punto de la grilla
# de 10 min ya es, en principio, un timestamp exacto también presente en la
# serie nativa de 5 min, esto debería encontrar siempre una coincidencia
# exacta (distancia 0); la tolerancia es solo un margen de seguridad. NO se
# usa para los puntos sospechosos (ver idx_sospechosos_grilla más abajo, que
# usa ceil en vez de tolerancia).
TOLERANCIA_MATCH = pd.Timedelta("5min")

# Si tenés la función `diagrama_solar` (y el módulo `vs` con Fn/Gamma) ya
# definidos en tu propio módulo de utilidades, importalos de ahí en vez de
# usar las versiones de este script para mantener todo consistente con el
# resto de tus diagramas. Acá se intenta importar `vs`, y si no se
# encuentra, se usa la fórmula de Spencer (1971) como respaldo equivalente.
try:
    from recurso_solar.utils import variables_solares as vs

    def _factor_excentricidad(tiempo):
        return np.array(vs.Fn(vs.Gamma(tiempo.dayofyear, tiempo.year)))
except ImportError:

    def _factor_excentricidad(tiempo):
        # Fórmula de Spencer (1971), equivalente estándar a vs.Fn(vs.Gamma(...))
        gamma = 2 * np.pi * (np.asarray(tiempo.dayofyear) - 1) / 365.0
        return (1.000110 + 0.034221 * np.cos(gamma) +
                0.001280 * np.sin(gamma) + 0.000719 * np.cos(2 * gamma) +
                0.000077 * np.sin(2 * gamma))


def calcular_posicion_solar(tiempos,
                            latdeg=LATdeg,
                            londeg=LONdeg,
                            alt=ALT_M,
                            gmt=GMT):
    """Azimut ([-180,180]), altura solar y cenit para una serie de
    timestamps (naive, hora local Uruguay), evaluados EXACTAMENTE en esos
    instantes, sin ningún corrimiento.

    A diferencia de diagrama_solar (que promedia datos en intervalos de
    PX_MIN minutos y por eso necesita evaluar la posición solar en el punto
    medio de cada intervalo para ser representativa), esta función se usa
    para los puntos sospechosos, que son instantes puntuales anotados a
    mano -no una etiqueta de intervalo agregado-, así que corresponde
    calcular la posición solar real en ese instante exacto."""
    tiempos_tz = pd.DatetimeIndex(pd.to_datetime(tiempos), tz=gmt)
    angs = pvlib.solarposition.get_solarposition(tiempos_tz,
                                                 latdeg,
                                                 londeg,
                                                 altitude=alt)
    azimut = angs.azimuth.to_numpy()
    azimut = np.where(azimut > 180, azimut - 360, azimut)
    return azimut, angs.elevation.to_numpy(), angs.zenith.to_numpy()


def diagrama_solar(I,
                   Tiempo,
                   PX,
                   EST,
                   LATdeg,
                   LONdeg,
                   alt,
                   GMT,
                   azimut_extra=None,
                   elevacion_extra=None,
                   label_extra="puntos a revisar",
                   zonas_sombra=None):
    """Diagrama solar (azimut vs. altura solar, coloreado por índice de
    claridad Kt) — misma función que ya usás, con el agregado OPCIONAL de
    superponer una segunda serie de puntos (azimut_extra / elevacion_extra)
    con un marcador distinto, y de marcar zonas rectangulares (zonas_sombra)
    donde se detectó sombreado real al filtrar los datos. Si no se pasan
    esos parámetros, el gráfico queda exactamente igual que la versión
    original.

    zonas_sombra: lista de dicts, cada uno con "azimut_min", "azimut_max" y
    opcionalmente "altura_min"/"altura_max" (si se omiten, se usa el borde
    inferior/superior natural del gráfico) y "label" para la leyenda. Se
    dibuja un rectángulo punteado por cada uno.

    Cada punto de `Tiempo` etiqueta el FIN del intervalo de PX minutos que
    agrega (label='right', closed='right'), así que el punto medio real de
    ese intervalo -el instante más representativo para calcular la
    posición solar- es (Tiempo - PX/2), no (Tiempo + PX/2)."""
    print("...espere unos segundos mientras se realiza el diagrama solar")
    I = np.array(I)
    Tiempo = pd.DatetimeIndex(Tiempo, tz=GMT)
    ANGS = pvlib.solarposition.get_solarposition(
        Tiempo - pd.Timedelta(
            minutes=PX / 2),  # punto medio real del intervalo (label='right')
        LATdeg,
        LONdeg,
        altitude=alt)

    fn = _factor_excentricidad(Tiempo)

    GAM = np.array(ANGS.azimuth)
    HSO = np.array(ANGS.elevation)
    GAM[GAM > 180] = GAM[GAM > 180] - 360
    ZEN = np.array(ANGS.zenith)

    index = np.argsort(I)

    GAMs = GAM[index]
    HSOs = HSO[index]
    ZENs = ZEN[index]
    Is = I[index]
    fns = np.array(fn)[index]

    Iet = I0 * fns
    with np.errstate(divide="ignore", invalid="ignore"):
        Kts = Is / (Iet * np.cos(ZENs * np.pi / 180))
    msk = HSOs > 3  # altura mayor a 3 grados

    # GRÁFICO #################################################################
    plt.figure(figsize=(16, 8))
    plt.scatter(
        GAMs[msk],
        HSOs[msk],
        c=Kts[msk],
        cmap=cm.afmhot,
        s=5,
        alpha=0.6,
        vmin=0,
        vmax=1,
    )

    ax = plt.gca()
    # Rango natural del eje de altura ANTES de agregar overlays, para que
    # las zonas de sombra sin altura_min/altura_max explícito se anclen al
    # borde real de los datos en vez de forzar el gráfico a expandirse.
    y_bottom, y_top = ax.get_ylim()

    if zonas_sombra:
        for zona in zonas_sombra:
            alt_min = zona.get("altura_min", y_bottom)
            alt_max = zona.get("altura_max", y_top)
            rect = Rectangle(
                (zona["azimut_min"], alt_min),
                zona["azimut_max"] - zona["azimut_min"],
                alt_max - alt_min,
                linewidth=2.2,
                linestyle="--",
                edgecolor="lime",
                facecolor="none",
                zorder=6,
                label=zona.get("label"),
            )
            ax.add_patch(rect)

    if azimut_extra is not None and elevacion_extra is not None:
        plt.scatter(
            azimut_extra,
            elevacion_extra,
            c="cyan",
            s=110,
            marker="x",
            linewidths=2.2,
            zorder=5,
            label=label_extra,
        )

    if (azimut_extra is not None
            and elevacion_extra is not None) or zonas_sombra:
        plt.legend(loc="upper right", fontsize=13)

    plt.rcParams["font.size"] = 16
    plt.rcParams["axes.labelsize"] = "large"
    plt.rcParams["xtick.labelsize"] = 16
    plt.rcParams["ytick.labelsize"] = 16
    plt.grid(linestyle="-", linewidth=1, color="lightgray")
    plt.title("estación  : " + EST)
    plt.xlabel(r"Ángulo azimutal [$^o$]")
    plt.ylabel(r"Altura solar [$^o$]")
    plt.tight_layout()
    plt.show()


def graficar_seleccion_interactiva(df_todo):
    """Scatter interactivo (Plotly) de P medida vs. P modelo (ajustado), con
    hover mostrando fecha/hora y las variables clave del instante. Los
    puntos por ENCIMA de la diagonal 1:1 son los que el modelo sobreestima;
    los que quedan por DEBAJO son los que subestima -que es lo que interesa
    reidentificar acá-. Sirve para volver a elegir a mano -pasando el
    mouse, haciendo zoom- los instantes sospechosos. Reemplaza el paso
    manual que antes se hacía con comparacion_medida_vs_modelo_interactivo.py,
    ahora ya con los datos remuestreados a 10 minutos (así que la lista
    vieja de puntos sospechosos, elegida sobre la grilla de 5 min, puede
    haber cambiado)."""
    # .rename_axis("fecha") fuerza el nombre del índice ANTES de resetearlo,
    # así la columna nueva se llama "fecha" sin importar si el índice de
    # df_todo ya tenía otro nombre (o ninguno) -reset_index().rename(...)
    # fallaba si el índice no se llamaba exactamente "index".
    df_plot = df_todo.rename_axis("fecha").reset_index()
    df_plot["dia"] = df_plot["fecha"].dt.strftime("%Y-%m-%d")
    df_plot["hora"] = df_plot["fecha"].dt.strftime("%H:%M")

    lim_max = float(
        np.nanmax(
            [df_plot["P_medida"].max(), df_plot["P_modelo_ajustado"].max()]))

    fig = px.scatter(
        df_plot,
        x="P_medida",
        y="P_modelo_ajustado",
        color="error_kW",
        color_continuous_scale="RdBu_r",
        color_continuous_midpoint=0,
        hover_data={
            "fecha": True,
            "dia": True,
            "hora": True,
            "GTI_modelada": ":.1f",
            "GTI_medida_independiente": ":.1f",
            "P_modelo_ajustado": ":.1f",
            "P_medida": ":.1f",
            "error_kW": ":.1f",
        },
        opacity=0.6,
        title=
        "P medida vs. P modelo (ajustado) — reselección de subestimados (debajo de la diagonal 1:1)",
        labels={
            "P_medida": "P medida [kW]",
            "P_modelo_ajustado": "P modelo ajustado [kW]",
            "error_kW": "Error (modelo - medida) [kW]",
        },
    )
    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=lim_max,
        y1=lim_max,
        line=dict(color="black", dash="dash", width=1.5),
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    fig.update_layout(template="plotly_white")

    fig.show()

    return fig


def main():
    # =============================================================================
    # 1. RUTAS
    # =============================================================================
    ruta_ghi_ct1 = rutas.DATOS_PROCESADOS / "GHI_filtrada_completada_CT1.csv"
    ruta_ghi_ct2 = rutas.DATOS_PROCESADOS / "GHI_filtrada_completada_CT2.csv"
    ruta_temp = rutas.TEMPERATURAS
    ruta_potencia = rutas.DATOS_PROCESADOS / "potencia_activa_exportada.csv"
    ruta_eliminados = rutas.DATOS_PROCESADOS / "eliminados_bandas_v3.csv"
    ruta_gti_medida = rutas.DATOS_PROCESADOS / "GTI_procesada_v6.csv"

    df_eliminados = pd.read_csv(ruta_eliminados, index_col=0)
    idx_eliminados = pd.to_datetime(df_eliminados.index)

    # =============================================================================
    # 2. CARGA DE SERIES CRUDAS (CT1 Y CT2 POR SEPARADO, SIN PROMEDIAR)
    # =============================================================================
    # GHI: ya viene en la grilla final de 10 min (CT1/CT2 con huecos
    # rellenados por LCIM), así que NO se remuestrea acá.
    ghi_ct1_df = pd.read_csv(ruta_ghi_ct1, index_col=0)
    ghi_ct1_df.index = pd.to_datetime(ghi_ct1_df.index)
    nombre_col_ghi = ghi_ct1_df.columns[0]
    ghi_ct1 = ghi_ct1_df.iloc[:, 0]

    ghi_ct2_df = pd.read_csv(ruta_ghi_ct2, index_col=0)
    ghi_ct2_df.index = pd.to_datetime(ghi_ct2_df.index)
    ghi_ct2 = ghi_ct2_df.iloc[:, 0]

    idx_ghi_comun = ghi_ct1.index.intersection(ghi_ct2.index)
    ghi_promedio = (ghi_ct1.loc[idx_ghi_comun] +
                    ghi_ct2.loc[idx_ghi_comun]) / 2.0
    ghi_promedio.name = nombre_col_ghi

    # Temperatura: sigue siendo nativa de 5 min -> se promedia CT1/CT2 y
    # RECIÉN DESPUÉS se remuestrea a 10 min, para quedar en la misma grilla
    # que el GHI final. temp_ct1/temp_ct2 se dejan en su resolución nativa
    # (se usan más abajo solo para mostrar el valor puntual de cada sensor
    # en la tabla de diagnóstico, no como insumo del modelo).
    df_temp = pd.read_csv(ruta_temp, index_col=0)
    df_temp.index = pd.to_datetime(df_temp.index)
    col_temp_ct1 = f"{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)"
    col_temp_ct2 = f"{NOMBRE_PLANTA} - Meteo CT2 - METEO TEMPERATURA AMBIENTE (ºC)"
    temp_ct1 = df_temp[col_temp_ct1]
    temp_ct2 = df_temp[col_temp_ct2]
    temp_promedio = df_temp[[col_temp_ct1, col_temp_ct2]].mean(axis=1)
    temp_promedio = temp_promedio.resample('10min',
                                           label='right',
                                           closed='right').mean()
    temp_promedio.name = "Temp_promedio_CT1_CT2"

    # GTI medida de forma independiente (plano del panel). Se usa acá SOLO
    # como chequeo cruzado puntual en instantes anómalos, no para calibrar
    # ningún parámetro -> no aplica el problema de circularidad discutido
    # para el modelo de transposición.
    df_gti_medida = pd.read_csv(ruta_gti_medida, index_col=0)
    df_gti_medida.index = pd.to_datetime(df_gti_medida.index)
    if "CSZ" in df_gti_medida.columns:
        df_gti_medida = df_gti_medida.drop(columns=["CSZ"])
    gti_medida = df_gti_medida.mean(axis=1)

    idx_comun = ghi_promedio.index.intersection(temp_promedio.index)
    ghi_promedio = ghi_promedio.loc[idx_comun]
    temp_promedio_sync = temp_promedio.loc[idx_comun]

    # --- Filtro: descartar instantes con GHI>0 y temperatura faltante ---
    # (si hay irradiancia pero no hay temperatura, planta_completa no puede
    # calcular bien la temperatura de celda; mejor excluir el instante que
    # alimentarlo con un dato faltante). OJO: en la versión anterior este
    # filtro operaba sobre variables `ghi`/`temp` que no estaban definidas
    # en este alcance (quedaban de una versión vieja del script) y nunca
    # llegaban a aplicarse sobre lo que realmente alimenta al modelo; acá se
    # aplica directamente sobre ghi_promedio/temp_promedio_sync.
    mask_excluir = (ghi_promedio > 0) & temp_promedio_sync.isna()
    idx_temp_faltante = ghi_promedio.index[mask_excluir]

    n_excluidos = len(idx_temp_faltante)
    print(
        f"[!] Excluyendo {n_excluidos} de {len(ghi_promedio)} registros con GHI>0 "
        f"y temperatura faltante ({100 * n_excluidos / len(ghi_promedio):.2f} %)"
    )

    ghi_promedio = ghi_promedio.drop(labels=idx_temp_faltante, errors="ignore")
    temp_promedio_sync = temp_promedio_sync.drop(labels=idx_temp_faltante,
                                                 errors="ignore")

    # Potencia medida: nativa de 5 min. Se descartan primero los puntos
    # "clavados" en ~1000/~2000 kW que ya identificaste en la grilla vieja
    # de 5 min (eliminados_bandas_v2.csv) y RECIÉN DESPUÉS se remuestrea a
    # 10 min, para que el promedio de cada bloque de 10 min no quede
    # contaminado por la parte del intervalo que ya sabés que es basura.
    # (No hace falta además restar idx_eliminados de idx_limpio más abajo:
    # si TODOS los puntos de 5 min de un bloque de 10 min fueron eliminados
    # acá, ese bloque queda NaN después del resample y se descarta solo al
    # hacer el .dropna() de la Sección 3.)
    df_pot = pd.read_csv(ruta_potencia, index_col=0)
    df_pot.index = pd.to_datetime(df_pot.index)
    df_pot = df_pot.drop(labels=idx_eliminados, errors="ignore")
    pot = df_pot[
        f"{NOMBRE_PLANTA} - Meter Satec PPC - POTENCIA ACTIVA EXPORTADA (kW)"]
    pot = pot.resample('10min', label='right', closed='right').mean()

    # =============================================================================
    # 3. EJECUCIÓN DEL MODELO Y SINCRONIZACIÓN
    # =============================================================================
    ghi_input = ghi_promedio.to_frame() if isinstance(
        ghi_promedio, pd.Series) else ghi_promedio
    df_res_planta = planta_completa(ghi_input, temp_promedio_sync.squeeze())

    pac = (df_res_planta["P_Neta_W"] / 1000.0).squeeze()  # [kW]
    pot = pot.squeeze()

    idx_sincro = pot.index.intersection(pac.index)
    df_sincro = pd.concat(
        {
            "pot": pot.loc[idx_sincro],
            "pac": pac.loc[idx_sincro]
        }, axis=1).dropna()

    idx_limpio = df_sincro.index
    pot_filtrada = df_sincro["pot"]
    pac_filtrada = df_sincro["pac"]
    gti_modelada = df_res_planta.loc[idx_limpio, "GTI_Wm2"]

    pac_corregida = aplicar_ajuste_cuadratico(pac_filtrada,
                                              pmax=PMAX_KW,
                                              truncar_negativos=True)

    # =============================================================================
    # 4. ARMADO DE LA TABLA COMPLETA (INSUMOS DE TODOS LOS INSTANTES)
    # =============================================================================
    df_todo = pd.DataFrame(
        {
            "GHI_CT1":
            ghi_ct1.reindex(
                idx_limpio, method="nearest", tolerance=TOLERANCIA_MATCH),
            "GHI_CT2":
            ghi_ct2.reindex(
                idx_limpio, method="nearest", tolerance=TOLERANCIA_MATCH),
            "Temp_CT1":
            temp_ct1.reindex(
                idx_limpio, method="nearest", tolerance=TOLERANCIA_MATCH),
            "Temp_CT2":
            temp_ct2.reindex(
                idx_limpio, method="nearest", tolerance=TOLERANCIA_MATCH),
            "GTI_modelada":
            gti_modelada,
            "GTI_medida_independiente":
            gti_medida.reindex(
                idx_limpio, method="nearest", tolerance=TOLERANCIA_MATCH),
            "P_modelo_sin_ajustar":
            pac_filtrada,
            "P_modelo_ajustado":
            pac_corregida,
            "P_medida":
            pot_filtrada,
        },
        index=idx_limpio,
    )
    df_todo["error_kW"] = df_todo["P_modelo_ajustado"] - df_todo["P_medida"]

    # =============================================================================
    # 3bis. GRÁFICO INTERACTIVO PARA RESELECCIONAR PUNTOS SOSPECHOSOS
    # =============================================================================
    # (numerada 3bis porque conceptualmente va después de tener P_modelo,
    # P_medida y error listos, aunque en el código quedó después de armar
    # df_todo por comodidad: ya tiene todas las columnas para el hover)
    if MOSTRAR_SELECCION_INTERACTIVA:
        graficar_seleccion_interactiva(df_todo)
        print("\n[!] Revisá el gráfico interactivo, identificá los puntos que "
              "subestiman (extremo azul) y actualizá PUNTOS_SOSPECHOSOS_STR "
              "arriba con los horarios nuevos antes de mirar la tabla de "
              "diagnóstico y los diagramas solares de más abajo.")

    # =============================================================================
    # 5. ARMADO DE LA TABLA DE DIAGNÓSTICO PARA LOS PUNTOS SOSPECHOSOS
    # =============================================================================
    idx_sospechosos = pd.to_datetime(PUNTOS_SOSPECHOSOS_STR)
    idx_derecha = pd.to_datetime(PUNTOS_DERECHA_STR)

    # Como el timestamp de cada intervalo de la serie etiqueta su FIN
    # (label='right', closed='right'), el instante anotado a mano cae
    # DENTRO del intervalo (t-10min, t] cuyo t es el primer múltiplo de 10
    # minutos IGUAL O POSTERIOR a ese horario -por eso se redondea hacia
    # ARRIBA (ceil) para encontrar el bloque correcto, en vez de buscar el
    # timestamp más cercano ("nearest" asignaría mal, según el desempate
    # interno de pandas, los casos que caen justo a mitad de camino entre
    # dos timestamps de la grilla, p. ej. minuto 35, a 5 min tanto de :30
    # como de :40)-.
    idx_sospechosos_grilla = idx_sospechosos.ceil(f"{int(PX_MIN)}min")

    df_diag = df_todo.reindex(idx_sospechosos_grilla)
    df_diag.insert(0, "timestamp_grilla_10min", idx_sospechosos_grilla)
    df_diag.index = idx_sospechosos  # se muestra el horario anotado a mano
    df_diag.index.name = "fecha_hora_anotada"

    # Posición solar en el instante EXACTO anotado a mano (no en el de la
    # grilla ni con corrimiento de punto medio: ver docstring de
    # calcular_posicion_solar).
    azimut_sosp, elevacion_sosp, zenit_sosp = calcular_posicion_solar(
        idx_sospechosos)
    df_diag["azimut_solar_deg"] = azimut_sosp
    df_diag["altura_solar_deg"] = elevacion_sosp

    df_diag_derecha = pd.DataFrame(index=idx_derecha)
    df_diag_derecha.insert(0, "timestamp_grilla_10min", idx_derecha)
    df_diag_derecha.index = idx_derecha  # se muestra el horario anotado a mano
    df_diag_derecha.index.name = "fecha_hora_anotada"
    azimut_sosp_derehca, elevacion_sosp_derecha, zenit_sosp_derecha = calcular_posicion_solar(
        idx_derecha)
    df_diag_derecha["azimut_solar_deg"] = azimut_sosp_derehca
    df_diag_derecha["altura_solar_deg"] = elevacion_sosp_derecha
    df_diag_derecha['GHI_CT1'] = ghi_ct1.loc[idx_derecha]
    df_diag_derecha['GHI_CT2'] = ghi_ct2.loc[idx_derecha]
    df_diag_derecha['Temp_CT1'] = temp_ct1.loc[idx_derecha]
    df_diag_derecha['Temp_CT2'] = temp_ct2.loc[idx_derecha]
    df_diag_derecha['GTI_modelada'] = gti_modelada.loc[idx_derecha]
    df_diag_derecha['GTI_medida_independiente'] = gti_medida.loc[idx_derecha]

    faltantes = df_diag[df_diag.isna().any(axis=1)]
    if not faltantes.empty:
        print(
            "\n[ADVERTENCIA] No se encontró un bloque de 10 min en la grilla "
            "para estos horarios anotados (revisá si cayeron fuera del "
            "índice sincronizado, p. ej. por el dropna de la Sección 3):")
        print(faltantes.index[df_diag.loc[faltantes.index].isna().any(axis=1)])

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    print("\n=======================================================")
    print("TABLA DE DIAGNÓSTICO: PUNTOS SOSPECHOSOS DE SUBESTIMACIÓN")
    print("=======================================================")
    df_diag_display = df_diag.copy()
    cols_numericas = df_diag_display.select_dtypes(include="number").columns
    df_diag_display[cols_numericas] = df_diag_display[cols_numericas].round(2)
    print(df_diag_display.to_string())

    ruta_salida = rutas.DATOS_PROCESADOS / "diagnostico_puntos_subestimados.csv"
    df_diag.to_csv(ruta_salida)
    df_diag_derecha.to_csv(rutas.DATOS_PROCESADOS /
                           "diagnostico_puntos_subestimados_caso_puntual.csv")
    print(f"\nTabla guardada en {ruta_salida}")
    # =============================================================================
    #  scatter con puntos sospechosos
    # =============================================================================
    plt.rcParams.update({
        'font.size': 13,
        'axes.labelsize': 15,
        'xtick.labelsize': 13,
        'ytick.labelsize': 13,
        'legend.fontsize': 13,
    })
    x = np.linspace(0, pac_corregida.max(), 100)
    plt.figure(figsize=(10, 6))
    plt.scatter(pot_filtrada, pac_filtrada, s=2, alpha=0.4, color='darkblue')
    plt.plot(x, x, color='red', linestyle='--', label='1:1')
    plt.scatter(pot_filtrada.loc[idx_sospechosos_grilla],
                pac_filtrada.loc[idx_sospechosos_grilla],
                color="black",
                s=15,
                label='Subestimación sistemática')
    plt.scatter(pot_filtrada.loc[idx_derecha],
                pac_filtrada.loc[idx_derecha],
                color='orange',
                s=15,
                label='Subestimación puntual')
    plt.xlabel("P medida [kW]")
    plt.ylabel("P modelada [kW]")

    plt.legend(loc='upper left')
    plt.grid(alpha=0.5)
    # /home/belen-espino/Documentos/Facultad/NIMBUS/imagenes/modelo_planta/diagnostico
    plt.savefig(
        f'{rutas.IMAGENES}/modelo_planta/diagnostico/dispersion_subestimados_transparente.png',
        transparent=True,
        dpi=300)
    plt.show()
    raise SystemExit(
        "Se detiene acá para que revises la tabla de diagnóstico y los diagramas solares de más abajo, antes de seguir con el resto del análisis."
    )
    # =============================================================================
    # 6. DIAGRAMA SOLAR CON LOS PUNTOS SOSPECHOSOS SUPERPUESTOS
    # =============================================================================
    # IMPORTANTE: acá usamos ghi_ct1 / ghi_ct2 CRUDAS, en su propio índice
    # nativo (NO df_todo["GHI_CT1"]/["GHI_CT2"], que están reindexadas sobre
    # idx_limpio). idx_limpio ya tiene descontado idx_eliminados -que ahora
    # incluye tu filtro de sombreado-, así que CUALQUIER serie reindexada
    # sobre idx_limpio va a mostrar el mismo hueco por construcción, sin
    # importar si esa serie individual tiene o no datos reales ahí. Para
    # comparar de verdad si el sombreado es real en cada sensor por
    # separado, hay que mirar cada uno ANTES de aplicar esa exclusión.
    diagrama_solar(
        ghi_ct1.to_numpy(),
        ghi_ct1.index,
        PX_MIN,
        "CT1 CRUDO (sin exclusiones) - con puntos sospechosos",
        LATdeg,
        LONdeg,
        ALT_M,
        GMT,
        azimut_extra=azimut_sosp,
        elevacion_extra=elevacion_sosp,
        label_extra="puntos subestimados a revisar",
    )

    diagrama_solar(
        ghi_ct2.to_numpy(),
        ghi_ct2.index,
        PX_MIN,
        "CT2 CRUDO (sin exclusiones) - con puntos sospechosos",
        LATdeg,
        LONdeg,
        ALT_M,
        GMT,
        azimut_extra=azimut_sosp,
        elevacion_extra=elevacion_sosp,
        label_extra="puntos subestimados a revisar",
        zonas_sombra=ZONAS_SOMBRA_CT2,
    )

    # Estas tres de acá abajo SÍ pasan por idx_limpio (post-filtrado), y por
    # lo dicho arriba las tres van a compartir el mismo hueco de sombreado
    # -no sirven para testear si el sombreado es real en un sensor y no en
    # el otro, pero sí sirven como referencia de "qué le queda al modelo
    # después de tu filtro actual".
    diagrama_solar(
        df_todo["GHI_CT1"].to_numpy(),
        idx_limpio,
        PX_MIN,
        "CT1 post-filtrado (idx_limpio) - con puntos sospechosos",
        LATdeg,
        LONdeg,
        ALT_M,
        GMT,
        azimut_extra=azimut_sosp,
        elevacion_extra=elevacion_sosp,
        label_extra="puntos subestimados a revisar",
    )

    diagrama_solar(
        df_todo["GHI_CT2"].to_numpy(),
        idx_limpio,
        PX_MIN,
        "CT2 post-filtrado (idx_limpio) - con puntos sospechosos",
        LATdeg,
        LONdeg,
        ALT_M,
        GMT,
        azimut_extra=azimut_sosp,
        elevacion_extra=elevacion_sosp,
        label_extra="puntos subestimados a revisar",
        zonas_sombra=ZONAS_SOMBRA_CT2,
    )

    diagrama_solar(
        df_todo["GHI_CT1"].fillna(df_todo["GHI_CT2"]).to_numpy(),
        idx_limpio,
        PX_MIN,
        "CT1/CT2 (relleno cruzado) post-filtrado - con puntos sospechosos",
        LATdeg,
        LONdeg,
        ALT_M,
        GMT,
        azimut_extra=azimut_sosp,
        elevacion_extra=elevacion_sosp,
        label_extra="puntos subestimados a revisar",
    )


if __name__ == "__main__":
    main()
