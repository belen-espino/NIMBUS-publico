"""
Modelado de irradiancia en el plano del módulo (GTI) para seguidor solar.

A partir de la GHI procesada, descompone la irradiancia en sus componentes
directa (DNI) y difusa (DHI), calcula los ángulos de seguimiento con
backtracking y estima la irradiancia total en el plano inclinado (GTI).
Compara el GTI modelado contra mediciones de piranómetros inclinados.

Estructura
----------
El cálculo de GTI a partir de GHI vive en funciones genéricas que reciben
``ghi`` y la configuración (sitio / seguidor) y NO leen archivos:
    - calcular_variables_solares
    - calcular_seguimiento
    - separar_ghi
    - calcular_gti
    - modelar_gti  (orquestador: GHI -> GTI, para usar en el pipeline)

La lectura de archivos, el filtrado por estación, la limpieza del
piranómetro y todas las gráficas de comparación están en el bloque
``if __name__ == "__main__"``.

Autores
-------
Belén

Historial
---------
[2026/03/06] - Última edición - Belén
[2026/06/02] - Modularización (funciones genéricas + main + modelar_gti) - Belén
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas


# Importo librerias necesarias
import matplotlib

matplotlib.use("TkAgg")

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import re

_MESES_ES = {
    'Jan': 'Ene', 'Feb': 'Feb', 'Mar': 'Mar', 'Apr': 'Abr', 'May': 'May',
    'Jun': 'Jun', 'Jul': 'Jul', 'Aug': 'Ago', 'Sep': 'Sep', 'Oct': 'Oct',
    'Nov': 'Nov', 'Dec': 'Dic',
}


def _traducir_meses(texto):
    return re.sub(r'\b(' + '|'.join(_MESES_ES) + r')\b',
                  lambda m: _MESES_ES[m.group(1)], texto)


class ConciseDateFormatterES(mdates.ConciseDateFormatter):
    """ConciseDateFormatter con abreviaturas de meses en español."""

    def format_ticks(self, values):
        return [_traducir_meses(t) for t in super().format_ticks(values)]

    def get_offset(self):
        return _traducir_meses(super().get_offset())
import plotly.express as px


from recurso_solar.utils.variables_solares import *
from recurso_solar.utils.programas_Agustin.FunPy.ver_datos_graficas import *
from recurso_solar.utils.utils_general import concatenar_dfs, calcular_metricas, plot_scatter_histograma
from recurso_solar.utils.utils_solar import fraccion_difusa_ruiz_arias
from config import sitio_planta, seguidor_planta, LIM_COSZ, rho

from pvlib import solarposition, tracking, irradiance, atmosphere
from pvlib.iam import ashrae

# ============================================================
#  Funciones genéricas: cálculo de GTI a partir de GHI
#  (reciben ghi y la configuración, no leen archivos)
# ============================================================


def corregir_index_solar(index, tz, offset_seg=150):
    """Convierte un índice con etiqueta al final del intervalo a un índice
    tz-aware centrado en el intervalo.

    Parameters
    ----------
    index : pd.DatetimeIndex
        Índice naive con la etiqueta al final del intervalo.
    tz : str
        Zona horaria (p. ej. 'America/Montevideo').
    offset_seg : float
        Segundos a restar para centrar el intervalo (2 min 30 s = 150 s).
    """
    return index.tz_localize(tz) - pd.Timedelta(seconds=offset_seg)


def calcular_variables_solares(ghi, sitio, lim_cosz=LIM_COSZ, offset_seg=150):
    """Calcula las variables solares necesarias para modelar GTI.

    Trabaja internamente con un único índice tz-aware centrado en el
    intervalo y devuelve el resultado con el índice original de ``ghi``.

    Parameters
    ----------
    ghi : pd.Series
        GHI [W/m2] indexada por fecha (etiqueta al final del intervalo).
    sitio : ConfigSitio
        Coordenadas, altitud y zona horaria de la estación.
    lim_cosz : float
        Coseno del ángulo cenital mínimo (para el índice de claridad).

    Returns
    -------
    pd.DataFrame con columnas:
        zenith, azimuth, cos_z, dni_extra, g0h, airmass, kt
    e índice igual al de ``ghi``.
    """
    index_orig = ghi.index
    index_solar = corregir_index_solar(index_orig, sitio.tz, offset_seg)

    solar = solarposition.get_solarposition(index_solar, sitio.lat, sitio.lon,
                                            sitio.altitud)
    zenith = solar["zenith"]  # zenit normal (da mejor que el aparente)
    cos_z = np.cos(np.radians(zenith))

    # Irradiancia normal extraterrestre (ya incluye el factor de corrección)
    dni_extra = irradiance.get_extra_radiation(index_solar)
    # Irradiancia horizontal extraterrestre
    g0h = dni_extra * cos_z
    g0h[g0h < 0] = 0

    # Masa de aire relativa, modelo Young 1994
    airmass = atmosphere.get_relative_airmass(zenith, "young1994")

    # Índice de claridad (alineado sobre el índice solar)
    ghi_solar = ghi.copy()
    ghi_solar.index = index_solar
    kt = irradiance.clearness_index(ghi_solar,
                                    zenith,
                                    dni_extra,
                                    min_cos_zenith=lim_cosz)

    out = pd.DataFrame({
        "zenith": zenith,
        "azimuth": solar["azimuth"],
        "cos_z": cos_z,
        "dni_extra": dni_extra,
        "g0h": g0h,
        "airmass": airmass,
        "kt": kt,
    })
    out.index = index_orig
    return out


def calcular_seguimiento(solar, seguidor):
    """Calcula los ángulos de seguimiento de un eje con backtracking.

    Parameters
    ----------
    solar : pd.DataFrame
        Salida de ``calcular_variables_solares`` (usa zenith y azimuth).
    seguidor : ConfigSeguidor
        Geometría del seguidor (axis_tilt, azimuths, gcr, max_angle).

    Returns
    -------
    pd.DataFrame de pvlib.tracking.singleaxis:
        tracker_theta, aoi, surface_tilt, surface_azimuth.
    """
    cross_axis_tilt = tracking.calc_cross_axis_tilt(seguidor.slope_azimuth,
                                                    seguidor.axis_tilt,
                                                    seguidor.axis_azimuth, 0)
    angulos = tracking.singleaxis(
        apparent_zenith=solar["zenith"],
        solar_azimuth=solar["azimuth"],
        axis_tilt=seguidor.axis_tilt,
        axis_azimuth=seguidor.axis_azimuth,
        backtrack=True,
        gcr=seguidor.gcr,
        max_angle=seguidor.max_angle,
        cross_axis_tilt=cross_axis_tilt,
    )
    return angulos


def separar_ghi(
    ghi,
    solar,
    modelo="ruiz_arias",
    lim_cosz=LIM_COSZ,
    a_coeff=8.645,
    b_coeff=0.613,
    max_zenith=87,
):
    """Descompone GHI en DNI y DHI.

    Parameters
    ----------
    ghi : pd.Series
        GHI [W/m2].
    solar : pd.DataFrame
        Salida de ``calcular_variables_solares``.
    modelo : {'boland', 'ruiz_arias'}
        Modelo de separación a aplicar.

    Returns
    -------
    pd.DataFrame con columnas:
        dni, dhi, kt   (y además 'fd' si modelo == 'ruiz_arias').

    Nota: con 'boland' la columna kt es la que calcula el propio modelo;
    con 'ruiz_arias' es el índice de claridad de ``solar``.
    """
    if modelo == "boland":
        a0 = -4.94  # Paper abal 2017 boland: fd = [1+ exp(a0 + a1*kt)]^-1
        a1 = 8.95
        a_coeff = a1
        b_coeff = -a0 / a1
        data = irradiance.boland(
            ghi,
            solar["zenith"],
            ghi.index.day_of_year,
            a_coeff=a_coeff,
            b_coeff=b_coeff,
            min_cos_zenith=lim_cosz,
            max_zenith=max_zenith,
        )
        return pd.DataFrame({
            "dni": data["dni"],
            "dhi": data["dhi"],
            "kt": data["kt"],
            "fd": data["dhi"] / ghi,
        })

    elif modelo == "ruiz_arias":
        # Fracción difusa con el modelo de Ruiz-Arias
        fd = fraccion_difusa_ruiz_arias(solar["kt"], solar["airmass"])
        # Difusa a partir de la fracción difusa
        dhi = ghi * fd
        # Directa normal a partir de la fracción difusa
        dni = ((1 - fd) * ghi) / solar["cos_z"]
        return pd.DataFrame({
            "dni": dni,
            "dhi": dhi,
            "kt": solar["kt"],
            "fd": fd,
        })

    else:
        raise ValueError("modelo debe ser 'boland' o 'ruiz_arias'")


def calcular_gti(ghi, sep, solar, seguimiento, albedo=rho, b_iam=0.06):
    """Estima el GTI sumando las componentes directa, difusa y reflejada.

    Parameters
    ----------
    ghi : pd.Series
        GHI [W/m2].
    sep : pd.DataFrame
        Salida de ``separar_ghi`` (usa dni y dhi).
    solar : pd.DataFrame
        Salida de ``calcular_variables_solares``.
    seguimiento : pd.DataFrame
        Salida de ``calcular_seguimiento``.
    albedo : float
        Albedo del terreno para la componente reflejada.
    b_iam : float
        Coeficiente b del modelo IAM de ASHRAE.

    Returns
    -------
    pd.DataFrame con columnas: gti, directa, difusa, reflejada.
    """
    cos_z = solar["cos_z"]
    dni = sep["dni"]
    dhi = sep["dhi"]

    # Ángulo de incidencia: incidencia rasante (90°) cuando el sol está
    # en el horizonte (cos_z == 0)
    aoi = seguimiento["aoi"].copy()
    aoi[cos_z == 0] = 90
    cos_aoi = np.cos(np.deg2rad(aoi))
    iam = ashrae(aoi, b=b_iam)

    # Componente directa: DNI proyectada sobre el plano del módulo,
    # corregida por el IAM
    directa = dni * cos_aoi
    directa = directa * iam

    # surface_tilt: 0 cuando el sol está en el horizonte
    surface_tilt = seguimiento["surface_tilt"].copy()
    surface_tilt[cos_z == 0] = 0

    # Componente difusa: modelo de Reindl
    difusa = irradiance.reindl(
        surface_tilt,
        seguimiento["surface_azimuth"],
        dhi,
        dni,
        ghi,
        solar["dni_extra"],
        solar["zenith"],
        solar["azimuth"],
    )

    # Componente reflejada: albedo constante
    reflejada = 0.5 * (1 - np.cos(np.deg2rad(surface_tilt))) * ghi * albedo

    gti = directa + difusa + reflejada

    return pd.DataFrame({
        "gti": gti,
        "directa": directa,
        "difusa": difusa,
        "reflejada": reflejada,
    })


def modelar_gti(ghi_df,
                sitio=sitio_planta,
                seguidor=seguidor_planta,
                modelo_sep='boland',
                col_ghi='GHI(W/m2)',
                albedo=rho,
                b_iam=0.06,
                lim_cosz=LIM_COSZ,
                offset_seg=150):
    """Modela el GTI a partir de un DataFrame de GHI.

    Condensa todo el pipeline GHI -> GTI:
        variables solares -> seguimiento -> separación -> transposición.

    Parameters
    ----------
    ghi_df : pd.DataFrame
        Debe contener la columna ``col_ghi`` con la GHI [W/m2], indexada
        por fecha (etiqueta al final del intervalo).
    sitio : ConfigSitio
    seguidor : ConfigSeguidor
    modelo_sep : {'boland', 'ruiz_arias'}
    col_ghi : str
        Nombre de la columna de GHI dentro de ``ghi_df``.
    albedo, b_iam, lim_cosz : float
        Parámetros de transposición / IAM / índice de claridad.

    Returns
    -------
    pd.Series
        GTI modelado [W/m2], con el índice de ``ghi_df``.
    """
    ghi = ghi_df[col_ghi].copy()

    solar = calcular_variables_solares(ghi,
                                       sitio,
                                       lim_cosz=lim_cosz,
                                       offset_seg=offset_seg)
    track = calcular_seguimiento(solar, seguidor)
    sep = separar_ghi(ghi, solar, modelo=modelo_sep, lim_cosz=lim_cosz)
    gti_df = calcular_gti(ghi, sep, solar, track, albedo=albedo, b_iam=b_iam)

    return gti_df["gti"].rename("GTI(W/m2)")


# ============================================================
#  Helpers de uso en el main (filtrado por estación)
# ============================================================


def filtrar_estacion(df, estacion, meses_verano, meses_invierno):
    """Filtra un DataFrame por estación según el mes del índice."""
    if estacion == "verano":
        return df[df.index.month.isin(meses_verano)]
    elif estacion == "invierno":
        return df[df.index.month.isin(meses_invierno)]
    return df


# ============================================================
#  Main: lectura de archivos, orquestación y gráficas
# ============================================================

if __name__ == "__main__":
    # --- Config script ---
    modelo_sep = 'boland'  # 'boland' o 'ruiz_arias'
    estacion = 'todas'  # 'verano' o 'invierno' o 'todas'

    meses_verano = [12, 1, 2]
    meses_invierno = [6, 7, 8]

    # Defino rutas
    carpeta_solar = rutas.DATOS_SOLARES_CRUDOS
    carpeta_GHI = rutas.DATOS_PROCESADOS
    CT = 'CT1'
    cts = ['CT1', 'CT2']
    cardinal = 'NORTE'
    cardinales = ['NORTE', 'SUR']
    fecha_lim = '2023-12'
    shift = 2

    sitio = sitio_planta
    seguidor = seguidor_planta

    plt.rcParams.update({
        'font.size': 13,
        'axes.labelsize': 15,
        'xtick.labelsize': 13,
        'ytick.labelsize': 13,
        'legend.fontsize': 13,
    })

    #############################################
    # Leo archivos GTI medidos, hago limpieza y los ordeno por fecha
    df_gti = pd.read_csv(rutas.DATOS_PROCESADOS / 'GTI_procesada_v6.csv',
                         index_col=0)
    df_gti.index = pd.to_datetime(df_gti.index)
    df_gti = df_gti.sort_index()
    df_gti = filtrar_estacion(df_gti, estacion, meses_verano, meses_invierno)

    for CT in cts:
        # --- Lectura de GHI (específico de mis datos) ---
        df_ghi = pd.read_csv(
            f'{carpeta_GHI}/GHI_{CT}_etiqueta_al_final_v10.csv', index_col=0)
        df_ghi.index = pd.to_datetime(df_ghi.index)
        df_ghi = filtrar_estacion(df_ghi, estacion, meses_verano,
                                  meses_invierno)

        ghi = df_ghi["GHI(W/m2)"].copy()

        # --- Pipeline genérico: variables solares ---
        solar = calcular_variables_solares(ghi, sitio)
        cos_z = solar["cos_z"]
        for cardinal in cardinales:
            GTI_medido = df_gti[f'GTI_{CT}_{cardinal}'].copy()
            # Shift para valores de GTI anteriores a 12/2023
            mask = GTI_medido.index < fecha_lim
            GTI_medido.loc[mask] = GTI_medido.loc[mask].shift(shift)
            #############################################

            # --- Pipeline genérico: seguimiento, separación, GTI ---
            track = calcular_seguimiento(solar, seguidor)

            sep = separar_ghi(ghi, solar, modelo=modelo_sep, lim_cosz=LIM_COSZ)
            dni = sep['dni']
            dhi = sep['dhi']
            kt = sep['kt']

            # Plot de la descomposición de la irradiancia para ver si tiene sentido
            irradiancia = pd.DataFrame(
                {
                    'ghi': ghi,
                    'dni': dni,
                    'dhi': dhi,
                    'kt': kt,
                    'dni_extra': solar['dni_extra'],
                    'CSZ': cos_z,
                },
                index=df_ghi.index)

            # Calculo GTI sumando las componentes directa, difusa y reflejada
            gti_df = calcular_gti(ghi, sep, solar, track, albedo=rho)
            GTI = gti_df['gti']

            GTI_medido[GTI_medido < 0] = 0
            x = np.linspace(0, int(GTI.max()), 100)

            print(
                f"Metricas para {CT}-{cardinal}, estacion {estacion} y modelo sep {modelo_sep}:\n"
                f"{calcular_metricas(GTI_medido, GTI)} con shift = {shift} en 2023"
            )
            print(CT, cardinal)
            # plot_scatter_histograma(GTI_medido,
            #                         GTI,
            #                         xlabel="GTI medido (W/m²)",
            #                         ylabel="GTI modelado (W/m²)")
            plt.rcParams.update({
                'font.size': 13,
                'axes.labelsize': 15,
                'xtick.labelsize': 13,
                'ytick.labelsize': 13,
                'legend.fontsize': 13,
            })

            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(GTI_medido, label='Medida', linewidth=2)
            ax.plot(GTI, label='Modelo', linewidth=2)
            # Ticks de fecha que se adaptan al zoom sin superponerse
            locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(ConciseDateFormatterES(locator))
            ax.set_xlabel('Fecha')
            ax.set_ylabel('GTI (W/m²)')
            ax.legend()
            ax.grid()
            plt.show()

            # plt.figure(figsize=(10, 5))
            # plt.scatter(GTI_medido, GTI, s=2, alpha=0.3, zorder=1)
            # plt.plot(x, x, '--', color='red', label='1:1', zorder=2)
            # plt.xlabel("GTI medido (W/m²)")
            # plt.ylabel("GTI modelado (W/m²)")
            # plt.legend()
            # plt.grid(alpha=0.4)
            # plt.title(f"Comparación de GTI - {CT}-{cardinal}")
            plt.show()
    raise SystemExit(
        "Fin del script de modelado de GTI. Se interrumpe antes de las gráficas finales."
    )
    # Diagnóstico del modelo de Ruiz-Arias (kt vs fd)
    plt.figure()
    plt.title(f"Modelo de {modelo_sep}: kt vs fd")
    plt.scatter(sep["kt"], sep["fd"], s=2, alpha=0.3)
    plt.xlabel("kt")
    plt.ylabel("fd")
    plt.show()

    plt.figure()
    plt.title("Descomposición de la Irradiancia")
    plt.plot(irradiancia.index, irradiancia.ghi, label="GHI(W/m2)")
    plt.plot(irradiancia.index, irradiancia.dni, label="DNI(W/m2)")
    plt.plot(irradiancia.index, irradiancia.dhi, label="DHI(W/m2)")
    plt.legend()
    plt.xlabel("Fecha")
    plt.ylabel("Irradiancia (W/m2)")
    plt.grid()
    plt.show()

    df_GTI = pd.DataFrame(
        {
            "GTI": GTI,
            "GTI_medido": GTI_medido,
            "MSK": 0 * GTI,
        },
        index=df_ghi.index,
    )

    df_GTI["periodo"] = np.where(df_GTI.index.hour < 12, "Mañana", "Tarde")
    df_GTI["year"] = df_GTI.index.year

    # --- Gráficas de comparación ---
    fig = px.scatter(
        df_GTI,
        x="GTI_medido",
        y="GTI",
        color="periodo",
        color_discrete_map={
            "Mañana": "red",
            "Tarde": "blue"
        },
        labels={
            "GTI_medido": "GTI medido (W/m²)",
            "GTI": "GTI modelado (W/m²)",
        },
        hover_data=["year"],
        opacity=0.3,
    )
    fig.add_scatter(
        x=GTI_medido,
        y=GTI_medido,
        mode="lines",
        name="x=y",
        line=dict(color="black"),
    )
    fig.update_traces(marker=dict(size=4))
    fig.update_layout(
        title=f"GTI modelado vs medido - Mañana vs Tarde - shift = {shift} "
        f"- modelo sep {modelo_sep} - estacion {estacion}", )
    fig.show()

    # Serie temporal: GTI modelado vs medido
    fig = px.scatter(
        df_GTI,
        x=df_GTI.index,
        y=["GTI", "GTI_medido"],
        labels={
            "index": "Fecha",
            "GTI": "GTI (W/m²)",
            "GTI_medido": "GTI medido (W/m²)",
        },
        title=
        f"shift = {shift} - estacion {estacion} - modelo sep {modelo_sep}",
    )

    mask = df_GTI["MSK"].to_numpy() == 1

    # Colores para la traza GTI (uno para MSK=0 y otro para MSK=1)
    colors_gti = np.where(mask, "#6B8E23", "royalblue")

    # Aplicar SOLO a la traza llamada "GTI"
    fig.update_traces(selector=dict(name="GTI"), marker=dict(color=colors_gti))
    for t in fig.data:
        print(t.name, t.marker.color)
    fig.show()
