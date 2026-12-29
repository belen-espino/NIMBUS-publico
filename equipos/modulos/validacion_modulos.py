import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import os

from config import specs_550, specs_555
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pvlib

# Carpetas de salida (independientes de desde dónde se ejecute)
DIR_IMG = rutas.carpeta(rutas.IMAGENES / "equipos" / "modulos")
DIR_RES = rutas.carpeta(rutas.RESULTADOS / "equipos" / "modulos")

# =============================================================================
# 1. PARÁMETROS ELÉCTRICOS Y NOMINALES (DATASHEET) - AMBOS MÓDULOS
# =============================================================================

# Puntos de referencia NMOT del datasheet (independientes del ajuste STC).
# IMPORTANTE: completar los valores de 550W con los del datasheet correspondiente.
# Los de 555W son los que ya habías usado.
# Puntos de referencia NMOT del datasheet (independientes del ajuste STC).
# IMPORTANTE: completar los valores de 550W con los del datasheet correspondiente.
# Los de 555W son los que ya habías usado.
nmot_ref = {
    "555W": {
        "irradiancia": 800.0,
        "temp_amb": 20.0,
        "wind_speed": 1.0,
        "p_mp": 420.0,
        "v_mp": 29.5,
        "i_mp": 14.23,
        "v_oc": 35.9,
        "i_sc": 14.96,
    },
    "550W": {
        "irradiancia": 800.0,
        "temp_amb": 20.0,
        "wind_speed": 1.0,
        "p_mp": 417,  # <-- completar con datasheet 550W
        "v_mp": 29.3,  # <-- completar con datasheet 550W
        "i_mp": 14.19,  # <-- completar con datasheet 550W
        "v_oc": 35.7,  # <-- completar con datasheet 550W
        "i_sc": 14.92,  # <-- completar con datasheet 550W
    },
}

modulos = {"555W": specs_555, "550W": specs_550}


# =============================================================================
# 2. AJUSTE DE PARÁMETROS CEC Y SIMULACIÓN DE CURVAS
# =============================================================================
def ajustar_cec(specs):
    """Ajusta los cinco parámetros del modelo CEC a partir de los datos STC."""
    return pvlib.ivtools.sdm.fit_cec_sam(
        celltype=specs["celltype"],
        v_mp=specs["v_mp"],
        i_mp=specs["i_mp"],
        v_oc=specs["v_oc"],
        i_sc=specs["i_sc"],
        alpha_sc=specs["alpha_sc"],
        beta_voc=specs["beta_voc"],
        gamma_pmp=specs["gamma_pmp"],
        cells_in_series=specs["cells_in_series"],
        temp_ref=specs["temp_ref"],
    )


def simular_punto(cec_coeffs, alpha_sc, g_poa, temp_cell):
    """
    Dado un set de coeficientes CEC de referencia, calcula el punto de
    máxima potencia (Vmp, Imp, Pmp) y Voc, Isc para una condición de
    irradiancia y temperatura de celda dadas.
    """
    I_L_ref, I_o_ref, R_s, R_sh_ref, a_ref, Adjust = cec_coeffs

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

    mpp = pvlib.pvsystem.max_power_point(*cec_params, method="newton")
    curve_pts = pvlib.pvsystem.singlediode(*cec_params, method="lambertw")

    def _get(d, key, idx):
        val = d[key] if not isinstance(d, tuple) else d[idx]
        return float(val.iloc[0]) if isinstance(val, pd.Series) else float(val)

    v_mp_sim = _get(mpp, "v_mp", None)
    i_mp_sim = _get(mpp, "i_mp", None)
    p_mp_sim = _get(mpp, "p_mp", None)
    v_oc_sim = _get(curve_pts, "v_oc", 1)
    i_sc_sim = _get(curve_pts, "i_sc", 0)

    return {
        "v_mp": v_mp_sim,
        "i_mp": i_mp_sim,
        "p_mp": p_mp_sim,
        "v_oc": v_oc_sim,
        "i_sc": i_sc_sim,
    }


def graficar_curva(
    v_vec, i_vec, p_vec, ref_puntos, sim_mpp, titulo, nombre_archivo, carpeta
):
    """
    Grafica la curva I-V (eje izq.) y P-V (eje der.) simuladas, marcando
    los puntos de datasheet (referencia) y el MPP simulado por el modelo CEC.
    Guarda el resultado como PNG en 'carpeta'.
    """
    fig, ax1 = plt.subplots(figsize=(9, 5.5))

    color_i = "tab:blue"
    color_p = "tab:red"

    ax1.set_xlabel("Tensión [V]", fontsize=11)
    ax1.set_ylabel("Corriente [A]", color=color_i, fontsize=11)
    ax1.plot(v_vec, i_vec, label="Curva I-V simulada", color=color_i, lw=2)
    ax1.tick_params(axis="y", labelcolor=color_i)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Puntos de referencia (datasheet), si están disponibles
    if ref_puntos.get("i_sc") is not None:
        ax1.plot(
            0,
            ref_puntos["i_sc"],
            "ro",
            label=f"Isc Datasheet ({ref_puntos['i_sc']:.2f} A)",
        )
    if ref_puntos.get("v_oc") is not None:
        ax1.plot(
            ref_puntos["v_oc"],
            0,
            "go",
            label=f"Voc Datasheet ({ref_puntos['v_oc']:.2f} V)",
        )
    if ref_puntos.get("v_mp") is not None and ref_puntos.get("i_mp") is not None:
        ax1.plot(
            ref_puntos["v_mp"],
            ref_puntos["i_mp"],
            "mo",
            label=f"MPP Datasheet ({ref_puntos['v_mp']:.2f} V, {ref_puntos['i_mp']:.2f} A)",
        )

    # MPP simulado por el modelo CEC (punto independiente del dato de datasheet)
    ax1.plot(
        sim_mpp["v_mp"],
        sim_mpp["i_mp"],
        "k^",
        label=f"MPP Simulado ({sim_mpp['v_mp']:.2f} V, {sim_mpp['i_mp']:.2f} A)",
    )

    ax2 = ax1.twinx()
    ax2.set_ylabel("Potencia [W]", color=color_p, fontsize=11)
    ax2.plot(
        v_vec, p_vec, label="Curva P-V simulada", color=color_p, linestyle="--", lw=2
    )
    ax2.tick_params(axis="y", labelcolor=color_p)
    if ref_puntos.get("p_mp") is not None:
        ax2.plot(
            ref_puntos["v_mp"],
            ref_puntos["p_mp"],
            "ks",
            label=f"Pmax Datasheet ({ref_puntos['p_mp']:.1f} W)",
        )

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="center left", fontsize=8)

    plt.title(titulo, fontsize=11)
    plt.tight_layout()

    ruta_fig = os.path.join(carpeta, nombre_archivo)
    plt.savefig(ruta_fig, dpi=150)
    plt.close(fig)
    print(f"Gráfico guardado en {ruta_fig}")


def curva_iv_completa(cec_coeffs, alpha_sc, g_poa, temp_cell, n_puntos=300):
    """
    Calcula la curva I-V y P-V completa (no solo el MPP) para graficar,
    junto con Voc e Isc simulados.
    """
    I_L_ref, I_o_ref, R_s, R_sh_ref, a_ref, Adjust = cec_coeffs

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

    curve_pts = pvlib.pvsystem.singlediode(*cec_params, method="lambertw")

    def _get(d, key, idx):
        val = d[key] if not isinstance(d, tuple) else d[idx]
        return float(val.iloc[0]) if isinstance(val, pd.Series) else float(val)

    v_oc_sim = _get(curve_pts, "v_oc", 1)

    photocurrent, sat_current, resistance_series, resistance_shunt, nNsVth = cec_params

    def _scalar(x):
        return float(x.iloc[0]) if isinstance(x, pd.Series) else float(x)

    v_vec = np.linspace(0, v_oc_sim, n_puntos)
    i_vec = pvlib.pvsystem.i_from_v(
        resistance_shunt=_scalar(resistance_shunt),
        resistance_series=_scalar(resistance_series),
        nNsVth=_scalar(nNsVth),
        voltage=v_vec,
        saturation_current=_scalar(sat_current),
        photocurrent=_scalar(photocurrent),
        method="lambertw",
    )
    p_vec = v_vec * i_vec

    return v_vec, i_vec, p_vec


def calcular_metricas(medida, estimativo):
    """Calcula MBD, RMSD, sigma, rMBD, rRMSD, rSigma

    Args:
        medida (pd.Series): medidas en tierra
        estimativo (pd.Series): estimativos por satelite

    Returns:
        pd.Series: serie con las metricas
    """

    error = estimativo - medida

    MBD = np.mean(error)
    RMSD = np.sqrt(np.mean(error**2))
    sigma = np.sqrt(np.mean((error - MBD) ** 2))

    rMBD = (MBD / np.mean(medida)) * 100
    rRMSD = (RMSD / np.mean(medida)) * 100
    rSigma = (sigma / np.mean(medida)) * 100

    return pd.Series(
        {
            "MBD": MBD,
            "RMSD": RMSD,
            "\u03c3": sigma,  # \u03C3 es el unicode de sigma
            "rMBD": rMBD,
            "rRMSD": rRMSD,
            "r\u03c3": rSigma,
        }
    )


# =============================================================================
# 3. VALIDACIÓN CUANTITATIVA: STC (chequeo de consistencia del ajuste)
#    Y NMOT (validación independiente) PARA AMBOS MÓDULOS
# =============================================================================
resultados = []

for nombre_mod, specs in modulos.items():
    coeffs = ajustar_cec(specs)

    # --- STC: el ajuste se hizo con estos datos, por lo que el error
    # esperado es cercano a cero. Sirve como chequeo de consistencia,
    # NO como validación independiente del modelo. ---
    sim_stc = simular_punto(coeffs, specs["alpha_sc"], g_poa=1000.0, temp_cell=25.0)
    ref_stc = {
        "v_mp": specs["v_mp"],
        "i_mp": specs["i_mp"],
        "p_mp": specs["v_mp"] * specs["i_mp"],
        "v_oc": specs["v_oc"],
        "i_sc": specs["i_sc"],
    }
    for var in ["v_mp", "i_mp", "p_mp", "v_oc", "i_sc"]:
        metricas = calcular_metricas(medida=ref_stc[var], estimativo=sim_stc[var])
        resultados.append(
            {
                "Módulo": nombre_mod,
                "Condición": "STC (consistencia)",
                "Variable": var,
                "Datasheet": ref_stc[var],
                "Simulado": sim_stc[var],
                "Error relativo [%]": metricas["rMBD"],
            }
        )

    # --- NMOT: punto NO usado en el ajuste, validación independiente ---
    ref_nmot = nmot_ref[nombre_mod]
    temp_cell_nmot = pvlib.temperature.faiman(
        poa_global=ref_nmot["irradiancia"],
        temp_air=ref_nmot["temp_amb"],
        wind_speed=ref_nmot["wind_speed"],
    )
    sim_nmot = simular_punto(
        coeffs,
        specs["alpha_sc"],
        g_poa=ref_nmot["irradiancia"],
        temp_cell=temp_cell_nmot,
    )
    for var in ["v_mp", "i_mp", "p_mp", "v_oc", "i_sc"]:
        if ref_nmot[var] is None:
            error_rel = np.nan
        else:
            metricas = calcular_metricas(medida=ref_nmot[var], estimativo=sim_nmot[var])
            error_rel = metricas["rMBD"]
        resultados.append(
            {
                "Módulo": nombre_mod,
                "Condición": "NMOT (independiente)",
                "Variable": var,
                "Datasheet": ref_nmot[var] if ref_nmot[var] is not None else np.nan,
                "Simulado": sim_nmot[var],
                "Error relativo [%]": error_rel,
            }
        )

    # --- Gráfico STC: curva completa + puntos de datasheet + MPP simulado ---
    v_stc, i_stc, p_stc = curva_iv_completa(
        coeffs, specs["alpha_sc"], g_poa=1000.0, temp_cell=25.0
    )
    graficar_curva(
        v_stc,
        i_stc,
        p_stc,
        ref_puntos=ref_stc,
        sim_mpp=sim_stc,
        titulo=f"Módulo {nombre_mod} - STC (1000 W/m², 25°C)",
        nombre_archivo=f"curva_{nombre_mod}_STC.png",
        carpeta=DIR_IMG,
    )

    # --- Gráfico NMOT: curva completa + puntos de datasheet + MPP simulado ---
    v_nmot, i_nmot, p_nmot = curva_iv_completa(
        coeffs,
        specs["alpha_sc"],
        g_poa=ref_nmot["irradiancia"],
        temp_cell=temp_cell_nmot,
    )
    graficar_curva(
        v_nmot,
        i_nmot,
        p_nmot,
        ref_puntos=ref_nmot,
        sim_mpp=sim_nmot,
        titulo=(
            f"Módulo {nombre_mod} - NMOT "
            f"({ref_nmot['irradiancia']:.0f} W/m², "
            f"Tamb={ref_nmot['temp_amb']:.0f}°C, "
            f"v={ref_nmot['wind_speed']:.0f} m/s, "
            f"Tcell={temp_cell_nmot:.1f}°C)"
        ),
        nombre_archivo=f"curva_{nombre_mod}_NMOT.png",
        carpeta=DIR_IMG,
    )


df_resultados = pd.DataFrame(resultados)

pd.set_option("display.float_format", lambda x: f"{x:.3f}")
print(df_resultados.to_string(index=False))

# Guardar a CSV para incluir como tabla en la tesis (misma carpeta que el script)
ruta_csv = DIR_RES / "validacion_cec_modulos.csv"
df_resultados.to_csv(ruta_csv, index=False)
print(f"\nResultados guardados en {ruta_csv}")
