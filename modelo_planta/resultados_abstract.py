import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

from modelo_planta.planta_completa import planta_completa
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# 1. CARGA Y PROCESAMIENTO DE DATOS
# =============================================================================

ruta_ghi = rutas.DATOS_PROCESADOS / "GHI_CT1_etiqueta_al_final_v9.csv"
ruta_temp = rutas.TEMPERATURAS
ruta_potencia = rutas.DATOS_PROCESADOS / "potencia_activa_exportada.csv"

ghi = pd.read_csv(ruta_ghi, index_col=0)
ghi.index = pd.to_datetime(ghi.index)

df_temp = pd.read_csv(ruta_temp, index_col=0)
df_temp.index = pd.to_datetime(df_temp.index)
temp = df_temp[f"{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)"]

# Homogenización de series temporales por intersección
idx_comun = ghi.index.intersection(temp.index)
ghi = ghi.loc[idx_comun]
temp = temp.loc[idx_comun]

df_pot = pd.read_csv(ruta_potencia, index_col=0)
df_pot.index = pd.to_datetime(df_pot.index)
pot = df_pot[f"{NOMBRE_PLANTA} - Meter Satec PPC - POTENCIA ACTIVA EXPORTADA (kW)"]

# Ejecución del modelo de simulación de planta completa
pac, gti, pac_perdidas = planta_completa(ghi, temp)
idx = pot.index.intersection(pac.index)

# Alineación final de variables simuladas y medidas
pot_medida = pot.loc[idx]
pot_modelo = pac.loc[idx]

# =============================================================================
# 2. FUNCIÓN DE MÉTRICAS DE ERROR
# =============================================================================


def calcular_metricas(medida, estimativo):
    """
    Calcula las métricas de desviación estadística entre la serie de potencia
    medida y la estimación simulada.
    """
    # Se eliminan registros con valores nulos para evitar inconsistencias
    valid_idx = medida.notna() & estimativo.notna()
    med = medida[valid_idx]
    est = estimativo[valid_idx]

    if len(med) == 0:
        return pd.Series(
            {m: np.nan for m in ["MBD", "RMSD", "\u03c3", "rMBD", "rRMSD", "r\u03c3"]}
        )

    error = est - med

    MBD = np.mean(error)
    RMSD = np.sqrt(np.mean(error**2))
    sigma = np.sqrt(np.mean((error - MBD) ** 2))

    mean_med = np.mean(med)
    rMBD = (MBD / mean_med) * 100 if mean_med != 0 else np.nan
    rRMSD = (RMSD / mean_med) * 100 if mean_med != 0 else np.nan
    rSigma = (sigma / mean_med) * 100 if mean_med != 0 else np.nan

    return pd.Series(
        {
            "MBD": MBD,
            "RMSD": RMSD,
            "\u03c3": sigma,
            "rMBD": rMBD,
            "rRMSD": rRMSD,
            "r\u03c3": rSigma,
        }
    )


# =============================================================================
# 3. SEGMENTACIÓN TEMPORAL POR AÑOS (2023, 2024, 2025)
# =============================================================================

anios = [2023, 2024, 2025]

for anio in anios:
    # Filtrado por año
    mask = pot_medida.index.year == anio
    med_anio = pot_medida[mask]
    mod_anio = pot_modelo[mask]

    if len(med_anio) > 0:
        metricas = calcular_metricas(med_anio, mod_anio)

        # Formateo de texto de métricas para el gráfico
        textstr = "\n".join(
            (
                f"MBD: {metricas['MBD']:.2f} kW",
                f"RMSD: {metricas['RMSD']:.2f} kW",
                f"$\sigma$: {metricas['\u03c3']:.2f} kW",
                f"rMBD: {metricas['rMBD']:.2f}%",
                f"rRMSD: {metricas['rRMSD']:.2f}%",
                f"r$\sigma$: {metricas['r\u03c3']:.2f}%",
            )
        )

        plt.figure(figsize=(8, 6))
        plt.scatter(med_anio, mod_anio, s=4, alpha=0.5, color="darkblue")
        plt.plot([0, med_anio.max()], [0, med_anio.max()], "r--", label="Línea 1:1")
        plt.title(f"Comparativa Potencia Medida vs Modelo - Año {anio}")
        plt.xlabel("Potencia Medida [kW]")
        plt.ylabel("Potencia Modelo [kW]")
        plt.grid(True)

        # Cuadro de texto con métricas
        props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)
        plt.gca().text(
            0.05,
            0.95,
            textstr,
            transform=plt.gca().transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=props,
        )
        plt.legend(loc="lower right")
        plt.tight_layout()

# =============================================================================
# 4. SEGMENTACIÓN POR ESTACIONES DEL AÑO (Solo 2024)
# =============================================================================

# Filtrado inicial para el año de estudio
mask_2024 = pot_medida.index.year == 2024
pot_med_2024 = pot_medida[mask_2024]
pot_mod_2024 = pot_modelo[mask_2024]

# Definición de estaciones del año (Criterio meteorológico hemisferio sur)
estaciones = {
    "Verano": pot_med_2024.index.month.isin([12, 1, 2]),
    "Otoño": pot_med_2024.index.month.isin([3, 4, 5]),
    "Invierno": pot_med_2024.index.month.isin([6, 7, 8]),
    "Primavera": pot_med_2024.index.month.isin([9, 10, 11]),
}

for est, mask_est in estaciones.items():
    med_est = pot_med_2024[mask_est]
    mod_est = pot_mod_2024[mask_est]

    if len(med_est) > 0:
        metricas = calcular_metricas(med_est, mod_est)

        textstr = "\n".join(
            (
                f"MBD: {metricas['MBD']:.2f} kW",
                f"RMSD: {metricas['RMSD']:.2f} kW",
                f"$\sigma$: {metricas['\u03c3']:.2f} kW",
                f"rMBD: {metricas['rMBD']:.2f}%",
                f"rRMSD: {metricas['rRMSD']:.2f}%",
                f"r$\sigma$: {metricas['r\u03c3']:.2f}%",
            )
        )

        plt.figure(figsize=(8, 6))
        plt.scatter(med_est, mod_est, s=4, alpha=0.5, color="forestgreen")
        plt.plot([0, med_est.max()], [0, med_est.max()], "r--", label="Línea 1:1")
        plt.title(f"Estación: {est} (Año 2024)")
        plt.xlabel("Potencia Medida [kW]")
        plt.ylabel("Potencia Modelo [kW]")
        plt.grid(True)

        props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)
        plt.gca().text(
            0.05,
            0.95,
            textstr,
            transform=plt.gca().transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=props,
        )
        plt.legend(loc="lower right")
        plt.tight_layout()

# =============================================================================
# 5. SEGMENTACIÓN POR RANGOS DE POTENCIA (> 100 kW vs <= 100 kW)
# =============================================================================

# Se utiliza la potencia medida en bornes de planta como umbral operativo de análisis
umbrales = {
    "Potencias Mayores a 5000 kW": pot_medida > 5000,
    "Potencias Menores o Iguales a 5000 kW": pot_medida <= 5000,
}

for desc, mask_u in umbrales.items():
    med_u = pot_medida[mask_u]
    mod_u = pot_modelo[mask_u]

    if len(med_u) > 0:
        metricas = calcular_metricas(med_u, mod_u)

        textstr = "\n".join(
            (
                f"MBD: {metricas['MBD']:.2f} kW",
                f"RMSD: {metricas['RMSD']:.2f} kW",
                f"$\sigma$: {metricas['\u03c3']:.2f} kW",
                f"rMBD: {metricas['rMBD']:.2f}%",
                f"rRMSD: {metricas['rRMSD']:.2f}%",
                f"r$\sigma$: {metricas['r\u03c3']:.2f}%",
            )
        )

        plt.figure(figsize=(8, 6))
        plt.scatter(med_u, mod_u, s=4, alpha=0.5, color="darkorange")
        plt.plot(
            [0, max(med_u.max(), mod_u.max())],
            [0, max(med_u.max(), mod_u.max())],
            "r--",
            label="Línea 1:1",
        )
        plt.title(f"Filtro Operativo: {desc}")
        plt.xlabel("Potencia Medida [kW]")
        plt.ylabel("Potencia Modelo [kW]")
        plt.grid(True)

        props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)
        plt.gca().text(
            0.05,
            0.95,
            textstr,
            transform=plt.gca().transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=props,
        )
        plt.legend(loc="lower right")
        plt.tight_layout()

plt.show()


# Propiedades visuales del cuadro de texto para las métricas
props_caja = dict(boxstyle="round", facecolor="wheat", alpha=0.5)

# --- 6.1. Segmentación Horaria Simétrica (Mañana vs. Tarde) ---
horas = pot_medida.index.hour
mask_manana = (horas >= 7) & (horas < 12)
mask_tarde = (horas >= 12) & (horas < 17)

seg_horaria = {
    "Régimen Matutino (07:00 a 12:00 h)": mask_manana,
    "Régimen Vespertino (12:00 a 17:00 h)": mask_tarde,
}

for desc, mask in seg_horaria.items():
    med_h = pot_medida[mask]
    mod_h = pot_modelo[mask]

    if len(med_h) > 0:
        metricas = calcular_metricas(med_h, mod_h)

        textstr = "\n".join(
            (
                f"MBD: {metricas['MBD']:.2f} kW",
                f"RMSD: {metricas['RMSD']:.2f} kW",
                f"$\sigma$: {metricas['\u03c3']:.2f} kW",
                f"rMBD: {metricas['rMBD']:.2f}%",
                f"rRMSD: {metricas['rRMSD']:.2f}%",
                f"r$\sigma$: {metricas['r\u03c3']:.2f}%",
            )
        )

        plt.figure(figsize=(8, 6))
        plt.scatter(med_h, mod_h, s=4, alpha=0.4, color="purple")
        plt.plot([0, med_h.max()], [0, med_h.max()], "r--", label="Línea 1:1")
        plt.title(desc)
        plt.xlabel("Potencia Medida [kW]")
        plt.ylabel("Potencia Modelo [kW]")
        plt.grid(True)

        # Inserción de métricas en la esquina superior izquierda
        plt.gca().text(
            0.05,
            0.95,
            textstr,
            transform=plt.gca().transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=props_caja,
        )
        plt.legend(loc="lower right")
        plt.tight_layout()


# --- 6.2. Segmentación por Variabilidad de GHI (Estabilidad Atmosférica) ---
columna_ghi = ghi.columns[0]
ghi_cambio = ghi[columna_ghi].diff().abs().reindex(pot_medida.index)

mask_estable = ghi_cambio <= 50
mask_transitorio = ghi_cambio > 50

seg_claridad = {
    "Régimen Estacionario (Cielo Despejado / Estable)": mask_estable,
    "Régimen Transitorio (Nubosidad Variable)": mask_transitorio,
}

for desc, mask in seg_claridad.items():
    med_c = pot_medida[mask]
    mod_c = pot_modelo[mask]

    if len(med_c) > 0:
        metricas = calcular_metricas(med_c, mod_c)

        textstr = "\n".join(
            (
                f"MBD: {metricas['MBD']:.2f} kW",
                f"RMSD: {metricas['RMSD']:.2f} kW",
                f"$\sigma$: {metricas['\u03c3']:.2f} kW",
                f"rMBD: {metricas['rMBD']:.2f}%",
                f"rRMSD: {metricas['rRMSD']:.2f}%",
                f"r$\sigma$: {metricas['r\u03c3']:.2f}%",
            )
        )

        plt.figure(figsize=(8, 6))
        plt.scatter(med_c, mod_c, s=4, alpha=0.4, color="teal")
        plt.plot([0, med_c.max()], [0, med_c.max()], "r--", label="Línea 1:1")
        plt.title(desc)
        plt.xlabel("Potencia Medida [kW]")
        plt.ylabel("Potencia Modelo [kW]")
        plt.grid(True)

        plt.gca().text(
            0.05,
            0.95,
            textstr,
            transform=plt.gca().transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=props_caja,
        )
        plt.legend(loc="lower right")
        plt.tight_layout()


# --- 6.3. Segmentación por Eficiencia Térmica Extrema del Sistema ---
ghi_reindexed = ghi[columna_ghi].reindex(pot_medida.index)
temp_reindexed = temp.reindex(pot_medida.index)

mask_alta_prod = ghi_reindexed > 400
mask_frio = mask_alta_prod & (temp_reindexed <= 15)
mask_calor = mask_alta_prod & (temp_reindexed > 25)

seg_termica = {
    "Operación en Condiciones Frías (Tamb <= 15°C)": mask_frio,
    "Operación en Condiciones Cálidas (Tamb > 25°C)": mask_calor,
}

for desc, mask in seg_termica.items():
    med_t = pot_medida[mask]
    mod_t = pot_modelo[mask]

    if len(med_t) > 0:
        metricas = calcular_metricas(med_t, mod_t)

        textstr = "\n".join(
            (
                f"MBD: {metricas['MBD']:.2f} kW",
                f"RMSD: {metricas['RMSD']:.2f} kW",
                f"$\sigma$: {metricas['\u03c3']:.2f} kW",
                f"rMBD: {metricas['rMBD']:.2f}%",
                f"rRMSD: {metricas['rRMSD']:.2f}%",
                f"r$\sigma$: {metricas['r\u03c3']:.2f}%",
            )
        )

        plt.figure(figsize=(8, 6))
        plt.scatter(med_t, mod_t, s=4, alpha=0.4, color="crimson")
        plt.plot(
            [0, max(med_t.max(), mod_t.max())],
            [0, max(med_t.max(), mod_t.max())],
            "r--",
            label="Línea 1:1",
        )
        plt.title(desc)
        plt.xlabel("Potencia Medida [kW]")
        plt.ylabel("Potencia Modelo [kW]")
        plt.grid(True)

        plt.gca().text(
            0.05,
            0.95,
            textstr,
            transform=plt.gca().transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=props_caja,
        )
        plt.legend(loc="lower right")
        plt.tight_layout()


# --- 6.4. Segmentación por Dinámica de Recorte (Clipping Activo en 1000 kW) ---
mask_lineal = pot_modelo < 1000.0
mask_clipping = pot_modelo >= 1000.0

seg_clipping = {
    "Régimen de Operación Lineal (< 1000 kW)": mask_lineal,
    "Régimen de Saturación por Clipping (>= 1000 kW)": mask_clipping,
}

for desc, mask in seg_clipping.items():
    med_cl = pot_medida[mask]
    mod_cl = pot_modelo[mask]

    if len(med_cl) > 0:
        metricas = calcular_metricas(med_cl, mod_cl)

        textstr = "\n".join(
            (
                f"MBD: {metricas['MBD']:.2f} kW",
                f"RMSD: {metricas['RMSD']:.2f} kW",
                f"$\sigma$: {metricas['\u03c3']:.2f} kW",
                f"rMBD: {metricas['rMBD']:.2f}%",
                f"rRMSD: {metricas['rRMSD']:.2f}%",
                f"r$\sigma$: {metricas['r\u03c3']:.2f}%",
            )
        )

        plt.figure(figsize=(8, 6))
        plt.scatter(med_cl, mod_cl, s=4, alpha=0.4, color="navy")
        plt.plot(
            [0, max(med_cl.max(), mod_cl.max())],
            [0, max(med_cl.max(), mod_cl.max())],
            "r--",
            label="Línea 1:1",
        )
        plt.title(desc)
        plt.xlabel("Potencia Medida [kW]")
        plt.ylabel("Potencia Modelo [kW]")
        plt.grid(True)

        plt.gca().text(
            0.05,
            0.95,
            textstr,
            transform=plt.gca().transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=props_caja,
        )
        plt.legend(loc="lower right")
        plt.tight_layout()

plt.show()
