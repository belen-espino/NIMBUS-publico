import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from modelo_planta.inversor_completo import inversor, CONFIG_PLANTA
from recurso_solar.modelo_gti import modelar_gti
from recurso_solar.utils.utils_general import calcular_metricas

# =============================================================================
# 1. CONFIGURACIÓN DE RUTAS DE ACCESO Y CÁLCULOS
# =============================================================================
ruta_ghi = rutas.DATOS_PROCESADOS / "GHI_CT1_etiqueta_al_final_v9.csv"
ruta_temp = rutas.TEMPERATURAS
ruta_potencia = rutas.DATOS_PROCESADOS / "potencia_inversores.csv"
ruta_eliminados = rutas.DATOS_PROCESADOS / "eliminados_bandas.csv"

# Carga de datos
ghi = pd.read_csv(ruta_ghi, index_col=0)
ghi.index = pd.to_datetime(ghi.index)

df_temp = pd.read_csv(ruta_temp, index_col=0)
df_temp.index = pd.to_datetime(df_temp.index)
temp = df_temp[f"{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)"]

df_pot_inversores = pd.read_csv(ruta_potencia, index_col=0)
df_pot_inversores.index = pd.to_datetime(df_pot_inversores.index)

# Carga e indexación de los instantes a descartar
df_eliminados = pd.read_csv(ruta_eliminados, index_col=0)
idx_eliminados = pd.to_datetime(df_eliminados.index)

# Filtrado por año de evaluación
anio = "2023"
temp = temp.loc[anio]
ghi = ghi.loc[anio]
df_pot_inversores = df_pot_inversores.loc[anio]

# Modelo GTI
gti = modelar_gti(ghi)
gti = gti.loc[anio]


def escenario(ghi, inversores):
    # Calcular potencia de cada inversor con el modelo completo
    for i, row in inversores.iterrows():
        inv_id = row["id"]
        n_str = row["n_str"]
        Pac = inversor_completo(ghi, n_str)
        print(f"Inversor {inv_id} - Potencia activa: {Pac}")


def perdidas_media_tension(Pac, Vac, cable, distancia_km, Tamb=25):
    """
    Calcula las pérdidas de potencia por efecto Joule en un circuito trifásico de
    Media Tensión empleando un enfoque vectorial para series temporales.
    """
    if cable == 240:
        R_ref = 0.143  # Resistencia nominal óhmica a Top°C (Ohm/km)
        Top = 59.3
    elif cable == 120:
        R_ref = 0.272  # Resistencia nominal óhmica a Top°C (Ohm/km)
        Top = 48.6
    else:
        raise ValueError("Sección de cable no válida. Elegir entre 120 o 240.")

    alpha_al = 0.00403  # Coeficiente térmico del aluminio
    factor_skin = 1.02  # Factor K para pasar de resistencia DC a AC (efecto pelicular)

    perdidas_mt_W = pd.Series(0.0, index=Pac.index)
    es_operativo = (Pac > 0) & (Vac > 0)

    if not es_operativo.any():
        return perdidas_mt_W

    Pac_op = Pac[es_operativo]
    Vac_op = Vac[es_operativo] if isinstance(Vac, pd.Series) else Vac
    Tamb_op = Tamb[es_operativo]

    I_mt = Pac_op / (np.sqrt(3) * Vac_op * 1.0)
    T_cable = Tamb_op + 15.0

    R_dc_temp = R_ref * (1.0 + alpha_al * (T_cable - Top))
    R_ac_dinamica = factor_skin * R_dc_temp

    resultado_calculo = 3.0 * R_ac_dinamica * distancia_km * (I_mt**2)
    perdidas_mt_W.loc[es_operativo] = resultado_calculo

    return perdidas_mt_W


def perdidas_trafo_dinamico(Pac, Tamb):
    """
    Calcula las pérdidas de potencia instantáneas (en Vatios) del transformador
    corrigiendo la potencia nominal mediante la pendiente de degradación térmica.
    """
    P_0 = 5700.0  # Pérdidas en vacío fijas (W)
    P_cc = 28500.0  # Pérdidas en cortocircuito a plena carga (W)

    Pac_filtrada = Pac.clip(lower=0.0)

    S_nominal_kva = np.where(
        Tamb <= 33.0,
        5700.0,
        5700.0 - 42.85714 * (Tamb - 33.0),
    )

    S_nominal_va = S_nominal_kva * 1000.0
    beta = Pac_filtrada / S_nominal_va

    perdidas_hierro = P_0
    perdidas_cobre = P_cc * (beta**2)
    perdidas_totales = perdidas_hierro + perdidas_cobre

    return pd.Series(perdidas_totales, index=Pac.index)


def planta_completa(ghi, Tamb):
    """
    Calcula la potencia neta total de la planta simulando el comportamiento
    energético independiente del CT1 y CT2.
    """
    potencia_total = 0
    perdidas = 0
    gti = modelar_gti(ghi)

    for centro in ["1", "2"]:
        potencia_trafo = 0

        for inv_id, datos in CONFIG_PLANTA.items():
            centro_id = inv_id[0]

            if centro_id == centro:
                P_inv, P_dc, P_ac = inversor(gti, Tamb, inv_id)
                potencia_trafo += P_inv

        perdidas += potencia_trafo
        potencia_trafo -= perdidas_trafo_dinamico(potencia_trafo, Tamb)

        if centro == "2":
            potencia_trafo -= perdidas_media_tension(
                potencia_trafo, Vac=31500, cable=120, distancia_km=0.180, Tamb=Tamb
            )

        potencia_total += potencia_trafo

    potencia_neta_final = potencia_total - perdidas_media_tension(
        potencia_total, Vac=31500, cable=240, distancia_km=0.498, Tamb=Tamb
    )

    potencia_neta_final = (potencia_total / 1000).clip(upper=10000.0)

    return potencia_neta_final, gti, perdidas / 1000


# =============================================================================
# 2. FUNCIÓN PARA GENERAR EL GRID DE SCATTERPLOTS Y ACUMULAR POTENCIAS
# =============================================================================
def graficar_bloque_inversores(etiquetas, titulo_grafico):
    fig, axes = plt.subplots(nrows=5, ncols=5, figsize=(18, 14))
    axes = axes.flatten()
    dict_metricas_bloque = {}

    df_medida_bloque = pd.DataFrame()
    df_modelo_ac_inv_bloque = pd.DataFrame()

    for idx_inv, etiqueta_inv in enumerate(etiquetas):
        ax = axes[idx_inv]

        etiqueta_puntos = etiqueta_inv.replace("-", ".")
        columnas_coincidentes = [
            c
            for c in df_pot_inversores.columns
            if (etiqueta_inv in c or etiqueta_puntos in c) and "POTENCIA ACTIVA" in c
        ]

        if not columnas_coincidentes:
            ax.set_title(f"Inv {etiqueta_inv} - Sin datos", fontsize=8)
            continue

        columna_buscada = columnas_coincidentes[0]
        pot_medida_inv = df_pot_inversores[columna_buscada]

        # Simulación individual del inversor
        pac_inv_ct_w, _, P_ac_w = inversor(gti, temp, etiqueta_inv)

        # Conversión a kW
        pac_salida_inv_kw = P_ac_w / 1000.0
        pac_modelo_kw = pac_inv_ct_w / 1000.0

        # Sincronización temporal EXCLUYENDO los instantes de eliminados_bandas
        idx_intersec = pot_medida_inv.index.intersection(
            pac_modelo_kw.index
        ).difference(idx_eliminados)

        pot_medida_filtrada = pot_medida_inv.loc[idx_intersec]
        pac_modelo_filtrada = pac_modelo_kw.loc[idx_intersec]
        pac_salida_inv_filtrada = pac_salida_inv_kw.loc[idx_intersec]

        # Acumulación para la comparación global
        df_medida_bloque[etiqueta_inv] = pot_medida_filtrada
        df_modelo_ac_inv_bloque[etiqueta_inv] = pac_salida_inv_filtrada

        # Métricas del inversor
        dict_metricas_bloque[etiqueta_inv] = calcular_metricas(
            pot_medida_filtrada, pac_modelo_filtrada
        )

        # Scatter Plot
        ax.scatter(
            pot_medida_filtrada,
            pac_modelo_filtrada,
            s=1.5,
            color="darkblue",
            alpha=0.3,
        )

        lims = [
            min(pot_medida_filtrada.min(), pac_modelo_filtrada.min()),
            max(pot_medida_filtrada.max(), pac_modelo_filtrada.max()),
        ]
        ax.plot(lims, lims, "r--", alpha=0.75, linewidth=1)

        ax.set_title(f"Inv {etiqueta_inv}", fontsize=9, pad=3)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.tick_params(axis="both", labelsize=7)

        if idx_inv % 5 == 0:
            ax.set_ylabel("Modelo AC [kW]", fontsize=8)
        if idx_inv >= 20:
            ax.set_xlabel("Medida AC [kW]", fontsize=8)

    plt.subplots_adjust(
        left=0.05, right=0.98, top=0.92, bottom=0.06, hspace=0.45, wspace=0.25
    )
    plt.suptitle(titulo_grafico, fontsize=13, y=0.97)

    return (
        pd.DataFrame(dict_metricas_bloque).T,
        df_medida_bloque,
        df_modelo_ac_inv_bloque,
    )


# =============================================================================
# 3. GENERACIÓN DE LAS FIGURAS INDEPENDIENTES Y ACUMULACIÓN TOTAL
# =============================================================================

# Bloque 1: Inversores 1-01 al 1-25
etiquetas_bloque_1 = [f"1-{i:02d}" for i in range(1, 26)]
df_metricas_b1, df_med_b1, df_mod_b1 = graficar_bloque_inversores(
    etiquetas_bloque_1,
    f"Diagramas de Dispersión AC (Modelo vs Medida) - Inversores 1-01 a 1-25 ({anio})",
)

# Bloque 2: Inversores 2-01 al 2-25
etiquetas_bloque_2 = [f"2-{i:02d}" for i in range(1, 26)]
df_metricas_b2, df_med_b2, df_mod_b2 = graficar_bloque_inversores(
    etiquetas_bloque_2,
    f"Diagramas de Dispersión AC (Modelo vs Medida) - Inversores 2-01 a 2-25 ({anio})",
)

# =============================================================================
# 4. COMPARACIÓN GLOBAL CON RECORTE / TOPE DE 10 000 kW
# =============================================================================
df_medida_total = pd.concat([df_med_b1, df_med_b2], axis=1)
df_modelo_ac_inv_total = pd.concat([df_mod_b1, df_mod_b2], axis=1)

# Suma global medida [kW]
suma_potencia_medida = df_medida_total.sum(axis=1)

# Suma global modelada con tope de 10 000 kW (10 MW)
POTENCIA_MAXIMA_KW = 10000.0
suma_potencia_modelo_ac = df_modelo_ac_inv_total.sum(axis=1).clip(
    upper=POTENCIA_MAXIMA_KW
)

# Cálculo de métricas globales de la suma recortada
metricas_suma_global = calcular_metricas(suma_potencia_medida, suma_potencia_modelo_ac)

# Gráfica de comparación temporal de las sumatorias totales
fig_sum, (ax_t, ax_sc) = plt.subplots(nrows=2, ncols=1, figsize=(12, 10))

# Subplot 1: Serie temporal
ax_t.plot(
    suma_potencia_medida.index,
    suma_potencia_medida,
    label="Suma Potencia Medida (Inversores)",
    color="tab:blue",
    alpha=0.8,
    linewidth=1.2,
)
ax_t.plot(
    suma_potencia_modelo_ac.index,
    suma_potencia_modelo_ac,
    label="Suma Potencia Modelada AC (Tope 10.000 kW)",
    color="tab:orange",
    linestyle="--",
    alpha=0.8,
    linewidth=1.2,
)
ax_t.axhline(
    y=POTENCIA_MAXIMA_KW,
    color="r",
    linestyle=":",
    alpha=0.6,
    label="Tope 10 MW",
)
ax_t.set_ylabel("Potencia Activa Total [kW]")
ax_t.set_title(
    f"Comparación Temporal: Suma AC Medida vs Modelada en Inversores (Capado a 10.000 kW) - {anio}"
)
ax_t.grid(True, linestyle=":", alpha=0.6)
ax_t.legend(loc="upper right")

# Subplot 2: Scatter plot global de las sumas
ax_sc.scatter(
    suma_potencia_medida,
    suma_potencia_modelo_ac,
    s=3,
    color="darkblue",
    alpha=0.4,
    label="Puntos de Simulación",
)
lims_sum = [
    min(suma_potencia_medida.min(), suma_potencia_modelo_ac.min()),
    max(suma_potencia_medida.max(), suma_potencia_modelo_ac.max()),
]
ax_sc.plot(lims_sum, lims_sum, "r--", alpha=0.75, linewidth=1.5, label="Línea 1:1")
ax_sc.set_xlabel("Suma de Potencia Activa Medida [kW]")
ax_sc.set_ylabel("Suma de Potencia Modelada AC (Tope 10.000 kW) [kW]")
ax_sc.set_title("Diagrama de Dispersión Global de Potencia AC Total")
ax_sc.grid(True, linestyle=":", alpha=0.6)
ax_sc.legend(loc="upper left")

plt.tight_layout()
plt.show()

# =============================================================================
# 5. RESUMEN DE MÉTRICAS EN CONSOLA
# =============================================================================
print("\n=======================================================")
print("RESUMEN DE MÉTRICAS AC - INVERSORES 1-01 A 1-25")
print("=======================================================")
print(df_metricas_b1.round(3))

print("\n=======================================================")
print("RESUMEN DE MÉTRICAS AC - INVERSORES 2-01 A 2-25")
print("=======================================================")
print(df_metricas_b2.round(3))

print("\n=======================================================")
print("MÉTRICAS GLOBALES: SUMA AC MEDIDA VS SUMA MODELO (LIMITADA A 10.000 kW)")
print("=======================================================")
print(metricas_suma_global.round(3))
