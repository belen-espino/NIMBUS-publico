import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress

from modelo_planta.inversor_completo import inversor
from recurso_solar.modelo_gti import modelar_gti
from recurso_solar.utils.utils_general import calcular_metricas

# =============================================================================
# 1. CONFIGURACIÓN DE PARÁMETROS Y RUTAS DE ACCESO
# =============================================================================
etiqueta_inv = "1-01"  # Identificador del inversor bajo estudio
ruta_ghi = rutas.DATOS_PROCESADOS / "GHI_CT1_etiqueta_al_final_v9.csv"
ruta_temp = rutas.TEMPERATURAS
ruta_potencia = rutas.DATOS_PROCESADOS / "potencia_inversores.csv"
ruta_eliminados = rutas.DATOS_PROCESADOS / "eliminados_bandas.csv"

# =============================================================================
# 2. CARGA Y PREPROCESAMIENTO DE SERIES TEMPORALES
# =============================================================================
# Importación de irradiancia global horizontal (GHI)
ghi = pd.read_csv(ruta_ghi, index_col=0)
ghi.index = pd.to_datetime(ghi.index)

# Importación y extracción del perfil de temperatura ambiente (Meteo CT1)
df_temp = pd.read_csv(ruta_temp, index_col=0)
df_temp.index = pd.to_datetime(df_temp.index)
temp = df_temp[f"{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)"]

# Importación de la base de datos de inversores
df_pot_inversores = pd.read_csv(ruta_potencia, index_col=0)
df_pot_inversores.index = pd.to_datetime(df_pot_inversores.index)

# Filtrado dinámico de la columna de potencia medida
columna_buscada = f"{NOMBRE_PLANTA} - Inverter 1.01 - POTENCIA ACTIVA (kW)"
if columna_buscada not in df_pot_inversores.columns:
    columna_buscada = [
        c
        for c in df_pot_inversores.columns
        if etiqueta_inv in c and "POTENCIA ACTIVA" in c
    ][0]

pot_medida_inv = df_pot_inversores[columna_buscada]

# =============================================================================
# 3. SIMULACIÓN DEL MODELO ENERGÉTICO INDIVIDUAL
# =============================================================================
gti = modelar_gti(ghi)

# Filtrar por año de evaluación
anio = "2023"
pot_medida_inv = pot_medida_inv.loc[anio]
gti = gti.loc[anio]
temp = temp.loc[anio]
ghi = ghi.loc[anio]

# Cálculo de potencia modelada
pac_inv_ct_w, pdc_neta_w, pac = inversor(gti, temp, etiqueta_inv)

# Escalado a kilovatios [kW]
pac_modelo_kw = pac_inv_ct_w / 1000.0
pdc_modelo_kw = pdc_neta_w / 1000.0

# =============================================================================
# 4. SINCRONIZACIÓN TEMPORAL Y EXCLUSIÓN DE REGISTROS (FILTRADO UNIFICADO)
# =============================================================================
# Carga del listado de instantes a descartar
df_eliminados = pd.read_csv(ruta_eliminados, index_col=0)
idx_eliminados = pd.to_datetime(df_eliminados.index)

# Generación del índice temporal válido: Intersección de modelos - descartes
idx = pot_medida_inv.index.intersection(pac_modelo_kw.index).difference(idx_eliminados)

# Sincronización vectorial de todas las series temporales
pot_medida_filtrada = pot_medida_inv.loc[idx]
pac_modelo_filtrada = pac_modelo_kw.loc[idx]
pdc_modelo_filtrada = pdc_modelo_kw.loc[idx]
ghi_intersec = ghi.loc[idx]
gti_intersec = gti.loc[idx]

# =============================================================================
# 5. VISUALIZACIÓN GRÁFICA Y ANÁLISIS DE CORRELACIÓN
# =============================================================================
fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, sharex=True, figsize=(11, 8))

# Subplot Superior: Curvas de potencia activa
ax1.plot(
    idx,
    pot_medida_filtrada,
    label=f"Medida Inv {etiqueta_inv} (AC)",
    color="tab:blue",
    alpha=0.8,
    linewidth=1.5,
)
ax1.plot(
    idx,
    pac_modelo_filtrada,
    label=f"Modelo Inv {etiqueta_inv} (AC Neta al CT)",
    color="tab:orange",
    linestyle="--",
    linewidth=1.5,
)
ax1.plot(
    idx,
    pdc_modelo_filtrada,
    label=f"Modelo Inv {etiqueta_inv} (DC Neta Entrada)",
    color="tab:red",
    linestyle=":",
    alpha=0.7,
    linewidth=1.5,
)
ax1.set_ylabel("Potencia Activa (kW)")
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend(loc="upper right")
ax1.set_title(
    f"Evaluación del Comportamiento Energético e Impacto de Pérdidas - Inversor {etiqueta_inv}"
)

# Subplot Inferior: Perfil de Irradiancia
columna_ghi = ghi_intersec.columns[0]
ax2.plot(idx, ghi_intersec[columna_ghi], label="GHI", color="tab:green")
ax2.plot(idx, gti_intersec, label="GTI", color="tab:purple")
ax2.set_xlabel("Fecha / Hora")
ax2.set_ylabel("Irradiancia ($W/m^2$)")
ax2.grid(True, linestyle=":", alpha=0.6)
ax2.legend(loc="upper right")

plt.tight_layout()

# Diagrama de Dispersión
plt.figure(figsize=(6, 6))
plt.scatter(
    pot_medida_filtrada,
    pac_modelo_filtrada,
    s=4,
    color="darkblue",
    alpha=0.5,
    label="Puntos de Simulación",
)
lims = [
    min(pot_medida_filtrada.min(), pac_modelo_filtrada.min()),
    max(pot_medida_filtrada.max(), pac_modelo_filtrada.max()),
]
plt.plot(lims, lims, "r--", alpha=0.75, zorder=3, label="Línea de Identidad (1:1)")
plt.xlabel("Potencia Activa Medida [kW]")
plt.ylabel("Potencia Activa Modelada AC Neta [kW]")
plt.title(f"Diagrama de Dispersión AC - Inversor {etiqueta_inv}")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="upper left")
plt.show()

# =============================================================================
# 6. DISTRIBUCIÓN DE FRECUENCIAS POR TRAMOS DE POTENCIA
# =============================================================================
bins = [0, 215 / 3, 2 * 215 / 3, 215]
labels = ["0-71.7 kW", "71.7-143.3 kW", "143.3-215 kW"]

medida_tramos = pd.cut(
    pot_medida_filtrada, bins=bins, labels=labels, include_lowest=True
)
modelo_tramos = pd.cut(
    pac_modelo_filtrada, bins=bins, labels=labels, include_lowest=True
)

freq_medida = medida_tramos.value_counts(sort=False)
freq_modelo = modelo_tramos.value_counts(sort=False)

N_medida_tramos = freq_medida.sum()
N_modelo_tramos = freq_modelo.sum()

freq_medida_pct = 100 * freq_medida / N_medida_tramos
freq_modelo_pct = 100 * freq_modelo / N_modelo_tramos

tabla_frecuencias = pd.DataFrame(
    {
        "Medida (N)": freq_medida,
        "Modelo (N)": freq_modelo,
        "Medida (%)": freq_medida_pct.round(2),
        "Modelo (%)": freq_modelo_pct.round(2),
    }
)

print("\nDistribución por tramos de potencia:")
print(tabla_frecuencias)
print(
    f"\nCantidad total de datos considerados:\nMedida: {N_medida_tramos}\nModelo: {N_modelo_tramos}"
)

# =============================================================================
# 7. CÁLCULO DE MÉTRICAS DEL MODELO AC
# =============================================================================
metricas_AC = calcular_metricas(pot_medida_filtrada, pac_modelo_filtrada)

print("\n======================================")
print("MÉTRICAS DEL MODELO AC - INVERSOR", etiqueta_inv)
print("======================================")
print(metricas_AC.round(3))

# =============================================================================
# 8. VERIFICACIÓN DE LINEALIDAD DEL ERROR (HETEROCEDASTICIDAD)
# =============================================================================
masca_dia = pot_medida_filtrada > 1.0
p_med_dia = pot_medida_filtrada[masca_dia]
p_mod_dia = pac_modelo_filtrada[masca_dia]

error_abs = np.abs(p_mod_dia - p_med_dia)

df_reg = pd.DataFrame({"P_med": p_med_dia, "Err_Abs": error_abs}).dropna()
df_reg = df_reg[np.isfinite(df_reg["P_med"]) & np.isfinite(df_reg["Err_Abs"])]

res_reg = linregress(df_reg["P_med"], df_reg["Err_Abs"])
m_slope, b_intercept, r_val, p_val, std_err = res_reg
r_cuadrado = r_val**2

df_binning = pd.DataFrame({"P_med": p_med_dia, "P_mod": p_mod_dia}).dropna()

num_tramos = 5
p_max = 215.0
bin_edges_5 = np.linspace(0, p_max, num_tramos + 1)
bin_labels_5 = [
    f"{bin_edges_5[i]:.1f}-{bin_edges_5[i+1]:.1f} kW" for i in range(num_tramos)
]

df_binning["Tramo"] = pd.cut(
    df_binning["P_med"], bins=bin_edges_5, labels=bin_labels_5, include_lowest=True
)

resumen_linealidad = []
for tramo, grupo in df_binning.groupby("Tramo", observed=False):
    if len(grupo) > 0:
        p_prom = grupo["P_med"].mean()
        err_tramo = grupo["P_mod"] - grupo["P_med"]
        rmsd_tramo = np.sqrt(np.mean(err_tramo**2))
        rrmsd_tramo = (rmsd_tramo / p_prom) * 100 if p_prom > 0 else 0

        resumen_linealidad.append(
            {
                "Tramo Potencia": tramo,
                "Pot. Media [kW]": p_prom,
                "RMSD Absoluto [kW]": rmsd_tramo,
                "rRMSD Relativo [%]": rrmsd_tramo,
            }
        )

tabla_linealidad = pd.DataFrame(resumen_linealidad)

# Visualización de heterocedasticidad
fig_lin, (ax_reg, ax_bins) = plt.subplots(nrows=1, ncols=2, figsize=(15, 5))

ax_reg.scatter(
    df_reg["P_med"],
    df_reg["Err_Abs"],
    s=3,
    color="navy",
    alpha=0.3,
    label="Residuos Absolutos",
)
x_line = np.array([df_reg["P_med"].min(), df_reg["P_med"].max()])
ax_reg.plot(
    x_line,
    m_slope * x_line + b_intercept,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Ajuste: |e| = {m_slope:.4f}·P + {b_intercept:.2f}\n(R² = {r_cuadrado:.3f})",
)
ax_reg.set_xlabel("Potencia Activa Medida [kW]")
ax_reg.set_ylabel("Error Absoluto |Modelo - Medida| [kW]")
ax_reg.set_title(f"Dispersión del Error Absoluto - Inversor {etiqueta_inv}")
ax_reg.grid(True, linestyle=":", alpha=0.6)
ax_reg.legend(loc="upper left")

ax_b1 = ax_bins
ax_b2 = ax_b1.twinx()

ax_b1.plot(
    tabla_linealidad["Tramo Potencia"],
    tabla_linealidad["RMSD Absoluto [kW]"],
    "o-",
    color="tab:blue",
    linewidth=2,
    label="RMSD [kW]",
)
ax_b2.plot(
    tabla_linealidad["Tramo Potencia"],
    tabla_linealidad["rRMSD Relativo [%]"],
    "s--",
    color="tab:orange",
    linewidth=2,
    label="rRMSD [%]",
)

ax_b1.set_xlabel("Intervalos de Potencia Activa")
ax_b1.set_ylabel("RMSD Absoluto [kW]", color="tab:blue")
ax_b2.set_ylabel("rRMSD Relativo [%]", color="tab:orange")
ax_bins.set_title("Evolución del Error por Tramo (5 Intervalos)")
ax_b1.tick_params(axis="x", rotation=15)
ax_b1.grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.show()

# =============================================================================
# 9. HISTOGRAMA DE SOBREESTIMACIÓN Y SUBESTIMACIÓN (PASO DE 10 kW)
# =============================================================================
df_sesgo = pd.DataFrame(
    {
        "P_med": pot_medida_filtrada[masca_dia],
        "P_mod": pac_modelo_filtrada[masca_dia],
    }
).dropna()

df_sesgo["Error"] = df_sesgo["P_mod"] - df_sesgo["P_med"]
df_sesgo["Condicion"] = np.where(
    df_sesgo["Error"] >= 0,
    "Sobreestimación (Modelo ≥ Medida)",
    "Subestimación (Modelo < Medida)",
)

paso = 10
bin_edges_10 = np.arange(0, 220 + paso, paso)
bin_labels_10 = [
    f"{int(bin_edges_10[i])}-{int(bin_edges_10[i+1])}"
    for i in range(len(bin_edges_10) - 1)
]

df_sesgo["Tramo_10kW"] = pd.cut(
    df_sesgo["P_med"],
    bins=bin_edges_10,
    labels=bin_labels_10,
    include_lowest=True,
)

conteo_sesgo_10 = (
    df_sesgo.groupby(["Tramo_10kW", "Condicion"], observed=False)
    .size()
    .unstack(fill_value=0)
)

cols_orden = [
    "Sobreestimación (Modelo ≥ Medida)",
    "Subestimación (Modelo < Medida)",
]
conteo_sesgo_10 = conteo_sesgo_10.reindex(columns=cols_orden, fill_value=0)

fig_hist, ax_h = plt.subplots(figsize=(14, 6))

ax_h.bar(
    bin_labels_10,
    conteo_sesgo_10["Sobreestimación (Modelo ≥ Medida)"],
    width=0.75,
    label="Sobreestimación ($P_{mod} \geq P_{med}$)",
    color="tab:red",
    alpha=0.85,
)

ax_h.bar(
    bin_labels_10,
    conteo_sesgo_10["Subestimación (Modelo < Medida)"],
    width=0.75,
    bottom=conteo_sesgo_10["Sobreestimación (Modelo ≥ Medida)"],
    label="Subestimación ($P_{mod} < P_{med}$)",
    color="tab:blue",
    alpha=0.85,
)

ax_h.set_xlabel("Intervalos de Potencia Activa Medida [kW]")
ax_h.set_ylabel("Cantidad de Registros (Puntos)")
ax_h.set_title(
    f"Histograma de potencias modeladas en tramos de 10 kW - Inversor {etiqueta_inv}"
)
plt.xticks(rotation=45, ha="right")
ax_h.grid(True, linestyle=":", alpha=0.6, axis="y")
ax_h.legend(loc="upper right")

plt.tight_layout()
plt.show()

# =============================================================================
# 10. HISTOGRAMA COMPARATIVO DE FRECUENCIAS: MEDIDA VS MODELADA (PASO DE 10 kW)
# =============================================================================
df_frecuencia = pd.DataFrame(
    {
        "P_med": pot_medida_filtrada[masca_dia],
        "P_mod": pac_modelo_filtrada[masca_dia],
    }
).dropna()

df_frecuencia["Tramo_med"] = pd.cut(
    df_frecuencia["P_med"],
    bins=bin_edges_10,
    labels=bin_labels_10,
    include_lowest=True,
)

df_frecuencia["Tramo_mod"] = pd.cut(
    df_frecuencia["P_mod"],
    bins=bin_edges_10,
    labels=bin_labels_10,
    include_lowest=True,
)

conteo_medida = df_frecuencia["Tramo_med"].value_counts(sort=False)
conteo_modelo = df_frecuencia["Tramo_mod"].value_counts(sort=False)

fig_comp, ax_c = plt.subplots(figsize=(14, 6))

x_pos = np.arange(len(bin_labels_10))

ax_c.bar(
    x_pos,
    conteo_medida,
    width=0.75,
    color="tab:blue",
    alpha=0.6,
    edgecolor="navy",
    linewidth=1,
    label="Potencia Medida",
)

ax_c.bar(
    x_pos,
    conteo_modelo,
    width=0.75,
    color="tab:orange",
    alpha=0.55,
    edgecolor="darkred",
    linewidth=1,
    label="Potencia Modelada AC",
)

ax_c.set_xlabel("Intervalos de Potencia Activa [kW]")
ax_c.set_ylabel("Cantidad Total de Registros (Puntos)")
ax_c.set_title(
    f"Comparación de Distribución de Frecuencias: Medida vs. Modelada - Inversor {etiqueta_inv}"
)
ax_c.set_xticks(x_pos)
ax_c.set_xticklabels(bin_labels_10, rotation=45, ha="right")
ax_c.grid(True, linestyle=":", alpha=0.6, axis="y")
ax_c.legend(loc="upper right")

plt.tight_layout()
plt.show()

# =============================================================================
# IMPRESIÓN DE ERRORES DETALLADOS POR TRAMOS DE POTENCIA (5 INTERVALOS)
# =============================================================================
resumen_errores_tramos = []

for tramo, grupo in df_binning.groupby("Tramo", observed=False):
    if len(grupo) > 0:
        p_med_k = grupo["P_med"]
        p_mod_k = grupo["P_mod"]
        p_prom_k = p_med_k.mean()

        # Residuos
        error_k = p_mod_k - p_med_k

        # Métricas absolutas [kW]
        mbe_k = error_k.mean()
        rmse_k = np.sqrt((error_k**2).mean())
        mae_k = np.abs(error_k).mean()

        # Métricas relativas [%] (Normalizadas respecto al promedio del tramo)
        rrmse_k = (rmse_k / p_prom_k) * 100 if p_prom_k > 0 else 0.0
        rmbe_k = (mbe_k / p_prom_k) * 100 if p_prom_k > 0 else 0.0

        resumen_errores_tramos.append(
            {
                "Tramo Potencia": tramo,
                "Registros (N)": len(grupo),
                "P_med Prom [kW]": p_prom_k,
                "MBE [kW]": mbe_k,
                "RMSE [kW]": rmse_k,
                "MAE [kW]": mae_k,
                "rRMSE [%]": rrmse_k,
                "rMBE [%]": rmbe_k,
            }
        )

tabla_errores_tramos = pd.DataFrame(resumen_errores_tramos)

print("\n=======================================================")
print(f"ANÁLISIS DE ERRORES POR TRAMOS DE POTENCIA - INVERSOR {etiqueta_inv}")
print("=======================================================")
print(tabla_errores_tramos.round(3).to_string(index=False))
