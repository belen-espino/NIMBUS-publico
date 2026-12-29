import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pvlib

# =============================================================================
# 0. ESTILO POR DEFECTO DE LAS FIGURAS
# =============================================================================
plt.rcParams.update(
    {
        "font.size": 13,
        "axes.labelsize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 13,
    }
)

# Colores: se toman del ciclo por defecto de matplotlib (C0, C1, C2, ...).
# Cada eje Y toma el color de su curva; los marcadores del datasheet usan los
# siguientes colores del ciclo.
COLOR_I = "C0"  # curva I-V (azul)
COLOR_P = "C1"  # curva P-V (naranja)
COLOR_ISC = "C2"
COLOR_VOC = "C3"
COLOR_MPP = "C4"
COLOR_PMAX = "C5"

# =============================================================================
# 1. PARÁMETROS ELÉCTRICOS Y NOMINALES (TRINA SOLAR VERTEX 555W)
# =============================================================================
celltype = "monoSi"
pdc0 = 555.0
v_mp = 31.8
i_mp = 17.45
v_oc = 38.1
i_sc = 18.56
alpha_sc = 0.0004 * i_sc  # +0.04 %/°C
beta_voc = -0.0025 * v_oc  # -0.25 %/°C
gamma_pdc = -0.34  # -0.34 %/°C
cells_in_series = 55
temp_ref = 25.0

# Referencias Datasheet NMOT
p_mp_nmot_ds = 420.0
v_mp_nmot_ds = 29.7
i_mp_nmot_ds = 14.15
v_oc_nmot_ds = 36.0
i_sc_nmot_ds = 14.95

# =============================================================================
# 2. AJUSTE DE PARÁMETROS CEC EN CONDICIÓN DE REFERENCIA
# =============================================================================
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


def simular_curvas_pv(g_poa, temp_cell):
    """Calcula los vectores V, I, P y métricas del modelo CEC para condiciones dadas."""
    cec_params = pvlib.pvsystem.calcparams_cec(
        effective_irradiance=g_poa,
        temp_cell=temp_cell,
        alpha_sc=alpha_sc,
        a_ref=a_ref,
        I_L_ref=I_L_ref,
        I_o_ref=I_o_ref,
        R_sh_ref=R_sh_ref,
        R_s=R_s,
        Adjust=Adjust,
    )

    res_sd = pvlib.pvsystem.singlediode(*cec_params, method="lambertw")

    if isinstance(res_sd, (dict, pd.DataFrame, pd.Series)):
        v_oc_val = float(res_sd["v_oc"])
        i_sc_val = float(res_sd["i_sc"])
    else:
        i_sc_val = float(res_sd[0])
        v_oc_val = float(res_sd[1])

    v_vec = np.linspace(0, v_oc_val, 300)

    photocurrent, sat_current, resistance_series, resistance_shunt, nNsVth = cec_params

    I_L = (
        float(photocurrent.iloc[0])
        if isinstance(photocurrent, pd.Series)
        else float(photocurrent)
    )
    I_o = (
        float(sat_current.iloc[0])
        if isinstance(sat_current, pd.Series)
        else float(sat_current)
    )
    R_s_val = (
        float(resistance_series.iloc[0])
        if isinstance(resistance_series, pd.Series)
        else float(resistance_series)
    )
    R_sh_val = (
        float(resistance_shunt.iloc[0])
        if isinstance(resistance_shunt, pd.Series)
        else float(resistance_shunt)
    )
    nNsVth_val = (
        float(nNsVth.iloc[0]) if isinstance(nNsVth, pd.Series) else float(nNsVth)
    )

    i_vec = pvlib.pvsystem.i_from_v(
        resistance_shunt=R_sh_val,
        resistance_series=R_s_val,
        nNsVth=nNsVth_val,
        voltage=v_vec,
        saturation_current=I_o,
        photocurrent=I_L,
        method="lambertw",
    )

    p_vec = v_vec * i_vec
    mpp_sim = pvlib.pvsystem.max_power_point(*cec_params, method="newton")

    return v_vec, i_vec, p_vec, v_oc_val, i_sc_val, mpp_sim


# =============================================================================
# 3. EVALUACIÓN CONDICIONES STC Y NMOT
# =============================================================================
# STC: 1000 W/m², Tcell = 25 °C
v_stc, i_stc, p_stc, voc_stc, isc_stc, mpp_stc = simular_curvas_pv(
    g_poa=1000.0, temp_cell=25.0
)

# NMOT: 800 W/m², Tamb = 20 °C, Viento = 1 m/s
temp_cell_nmot = pvlib.temperature.faiman(
    poa_global=800.0, temp_air=20.0, wind_speed=1.0
)
v_nmot, i_nmot, p_nmot, voc_nmot, isc_nmot, mpp_nmot = simular_curvas_pv(
    g_poa=800.0, temp_cell=temp_cell_nmot
)

# =============================================================================
# 4. GRÁFICO 1: CONDICIONES ESTÁNDAR (STC)
# =============================================================================
fig1, ax1_stc = plt.subplots(figsize=(8, 6))

ax1_stc.set_xlabel("Tensión (V)")
ax1_stc.set_ylabel("Corriente (A)", color=COLOR_I)
ax1_stc.plot(v_stc, i_stc, label="Curva I-V Simulada STC", color=COLOR_I, lw=2)
ax1_stc.tick_params(axis="y", labelcolor=COLOR_I)
ax1_stc.set_xlim(0, 42)
ax1_stc.set_ylim(0, 20)
ax1_stc.grid(True, linestyle=":", alpha=0.6)

# Marcadores Datasheet STC
ax1_stc.plot(0, i_sc, "o", color=COLOR_ISC, label=f"Isc Datasheet ({i_sc} A)")
ax1_stc.plot(v_oc, 0, "o", color=COLOR_VOC, label=f"Voc Datasheet ({v_oc} V)")
ax1_stc.plot(
    v_mp, i_mp, "o", color=COLOR_MPP, label=f"MPP Datasheet ({v_mp} V, {i_mp} A)"
)

ax2_stc = ax1_stc.twinx()
ax2_stc.set_ylabel("Potencia (W)", color=COLOR_P)
ax2_stc.plot(
    v_stc,
    p_stc,
    label="Curva P-V Simulada STC",
    color=COLOR_P,
    linestyle="--",
    lw=2,
)
ax2_stc.tick_params(axis="y", labelcolor=COLOR_P)
ax2_stc.set_ylim(0, 600)
ax2_stc.plot(v_mp, pdc0, "s", color=COLOR_PMAX, label=f"Pmax Datasheet ({pdc0} W)")

lines_1, labels_1 = ax1_stc.get_legend_handles_labels()
lines_2, labels_2 = ax2_stc.get_legend_handles_labels()
ax1_stc.legend(lines_1 + lines_2, labels_1 + labels_2, loc="lower center")

# ax1_stc.set_title(
#     "Característica del Módulo\n"
#     "Condiciones Estándar de Medida (STC: 1000 W/m², 25°C)"
# )

fig1.tight_layout()
plt.show()

# =============================================================================
# 5. GRÁFICO 2: CONDICIONES NOMINALES (NMOT)
# =============================================================================
fig2, ax1_nmot = plt.subplots(figsize=(9, 5.5))

ax1_nmot.set_xlabel("Tensión (V)")
ax1_nmot.set_ylabel("Corriente (A)", color=COLOR_I)
ax1_nmot.plot(
    v_nmot,
    i_nmot,
    label=f"Curva I-V Simulada NMOT (Tcell={temp_cell_nmot:.1f}°C)",
    color=COLOR_I,
    lw=2,
)
ax1_nmot.tick_params(axis="y", labelcolor=COLOR_I)
ax1_nmot.set_xlim(0, 42)
ax1_nmot.set_ylim(0, 20)
ax1_nmot.grid(True, linestyle=":", alpha=0.6)

# Marcadores Datasheet NMOT
ax1_nmot.plot(
    0,
    i_sc_nmot_ds,
    "o",
    color=COLOR_ISC,
    label=f"Isc NMOT Datasheet ({i_sc_nmot_ds} A)",
)
ax1_nmot.plot(
    v_oc_nmot_ds,
    0,
    "o",
    color=COLOR_VOC,
    label=f"Voc NMOT Datasheet ({v_oc_nmot_ds} V)",
)
ax1_nmot.plot(
    v_mp_nmot_ds,
    i_mp_nmot_ds,
    "o",
    color=COLOR_MPP,
    label=f"MPP NMOT Datasheet ({v_mp_nmot_ds} V, {i_mp_nmot_ds} A)",
)

ax2_nmot = ax1_nmot.twinx()
ax2_nmot.set_ylabel("Potencia (W)", color=COLOR_P)
ax2_nmot.plot(
    v_nmot,
    p_nmot,
    label="Curva P-V Simulada NMOT",
    color=COLOR_P,
    linestyle="--",
    lw=2,
)
ax2_nmot.tick_params(axis="y", labelcolor=COLOR_P)
ax2_nmot.set_ylim(0, 600)
ax2_nmot.plot(
    v_mp_nmot_ds,
    p_mp_nmot_ds,
    "s",
    color=COLOR_PMAX,
    label=f"Pmax NMOT Datasheet ({p_mp_nmot_ds} W)",
)

lines_1, labels_1 = ax1_nmot.get_legend_handles_labels()
lines_2, labels_2 = ax2_nmot.get_legend_handles_labels()
ax1_nmot.legend(lines_1 + lines_2, labels_1 + labels_2, loc="center left")

ax1_nmot.set_title(
    "Característica del Módulo\n" "Condiciones NMOT (800 W/m², Tamb=20°C, v=1m/s)"
)

fig2.tight_layout()
plt.show()
