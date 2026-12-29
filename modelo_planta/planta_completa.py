import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas

from modelo_planta.inversor_completo import inversor, CONFIG_PLANTA
from recurso_solar.modelo_gti import modelar_gti
import pandas as pd
import numpy as np
import math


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

    Parameters:
    Pac (pd.Series): Potencia activa total que ingresa al circuito de MT (W).
    Vac (float o pd.Series): Tensión de línea en Media Tensión (V).
    cable (int): Sección del conductor de aluminio (120 o 240 mm²).
    distancia_km (float): Longitud del ramal de media tensión en kilómetros (km).
    Tamb (pd.Series): Temperatura ambiente instantánea medida por el SCADA (°C).

    Returns:
    pd.Series: Pérdidas de potencia totales en el tramo de MT (W).
    """
    # 1. Asignación de parámetros de catálogo (Aluminio XLPE)
    # Nota: Se corrigen las tuplas por valores flotantes empleando el punto decimal.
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

    # 2. Inicialización del vector de pérdidas con la estructura del índice temporal
    perdidas_mt_W = pd.Series(0.0, index=Pac.index)

    # 3. Definición de la máscara operativa (filtro para evitar divisiones por cero o potencias inversas)
    # Se evalúa que la potencia activa y la tensión sean estrictamente mayores a cero
    es_operativo = (Pac > 0) & (Vac > 0)

    if not es_operativo.any():
        return perdidas_mt_W

    # Filtrado de vectores para el cálculo de los puntos con operación activa
    Pac_op = Pac[es_operativo]
    # Se asume la flexibilidad por si Vac se introduce como escalar o como Series
    Vac_op = Vac[es_operativo] if isinstance(Vac, pd.Series) else Vac
    Tamb_op = Tamb[es_operativo]

    # 4. Cálculo de la corriente trifásica eficaz por conductor de fase (cos phi = 1.0)
    I_mt = Pac_op / (np.sqrt(3) * Vac_op * 1.0)

    # 5. Estimación dinámica de la temperatura del conductor
    T_cable = Tamb_op + 15.0

    # 6. Corrección de la resistencia óhmica por temperatura y efecto pelicular
    R_dc_temp = R_ref * (1.0 + alpha_al * (T_cable - Top))
    R_ac_dinamica = factor_skin * R_dc_temp

    # 7. Evaluación de la ecuación general de pérdidas por efecto Joule trifásico
    # Ploss = 3 * R_ac * L * I²
    resultado_calculo = 3.0 * R_ac_dinamica * distancia_km * (I_mt**2)

    # Asignación de los resultados calculados a las posiciones horarias correspondientes
    perdidas_mt_W.loc[es_operativo] = resultado_calculo

    return perdidas_mt_W


def perdidas_trafo_dinamico(Pac: pd.Series, Tamb: pd.Series) -> pd.Series:
    """Calcula las pérdidas de potencia instantáneas (W) del transformador

    según los datos de catálogo (Po = 5700 W, Pcc = 28500 W @ 5700 kVA).

    Parameters:
    Pac (pd.Series): Potencia activa proveniente de la etapa de Baja Tensión (W).
    Tamb (pd.Series): Temperatura ambiente registrada en SCADA (°C).

    Returns:
    pd.Series: Pérdidas totales combinadas (Hierro + Cobre) en Vatios (W).
    """
    # Parámetros nominales de catálogo
    P_0 = 5700.0  # Pérdidas en vacío (W)
    P_cc = 28500.0  # Pérdidas en cortocircuito a S_base (W)
    S_base_va = 5700000.0  # Potencia base de catálogo (VA)

    # Filtro de potencias inversas o ruidos nocturnos
    Pac_filtrada = Pac.clip(lower=0.0)

    # Cálculo de pérdidas cuadráticas en el cobre (equivalente a 3 * Rcc * I^2)
    perdidas_cobre = P_cc * ((Pac_filtrada / S_base_va) ** 2)

    # Pérdidas totales combinadas
    perdidas_totales = P_0 + perdidas_cobre

    return pd.Series(perdidas_totales, index=Pac.index)


import numpy as np
import pandas as pd
import pandas as pd


def planta_completa(
    ghi: pd.Series,
    Tamb: pd.Series,
    offset_seg: int = 300,
) -> pd.DataFrame:
    """Calcula la potencia neta de la planta fotovoltaica y determina el desglose
    de pérdidas energéticas brutas instantáneas en vatios (W) a partir de la
    potencia DC de entrada a los inversores.

    Parameters:
    -----------
    ghi : pd.Series
        Irradiancia Global Horizontal (W/m²).
    Tamb : pd.Series
        Temperatura ambiente (°C).

    Returns:
    --------
    pd.DataFrame : DataFrame con las series temporales de potencias y pérdidas
    brutas por subsistema expresadas en W.
    """
    # Asegurar que ghi y Tamb sean Series (por si llegan como DataFrame de una columna)
    ghi = ghi.squeeze() if isinstance(ghi, pd.DataFrame) else ghi
    Tamb = Tamb.squeeze() if isinstance(Tamb, pd.DataFrame) else Tamb

    idx_comun = ghi.index.intersection(Tamb.index)
    ghi = ghi.loc[idx_comun]
    Tamb = Tamb.loc[idx_comun]

    # --- Filtro: descartar instantes con GHI>0 y temperatura faltante ---
    mask_excluir = (ghi > 0) & Tamb.isna()
    idx_temp_faltante = ghi.index[mask_excluir]

    n_excluidos = len(idx_temp_faltante)
    print(
        f"[!] Excluyendo {n_excluidos} de {len(ghi)} registros con GHI>0 "
        f"y temperatura faltante ({100*n_excluidos/len(ghi):.2f} %)"
    )

    ghi = ghi.drop(labels=idx_temp_faltante, errors="ignore")
    Tamb = Tamb.drop(labels=idx_temp_faltante, errors="ignore")

    # 2. RECONVERSIÓN CLAVE: Reconstruir DataFrame con la columna que exige modelar_gti
    ghi = ghi.to_frame(name="GHI(W/m2)")

    gti = modelar_gti(
        ghi, offset_seg=offset_seg
    )  # GTI transpuesto a plano de módulos (W/m²)

    # Inicialización de vectores de potencia real y pérdidas brutas (W)
    P_in_dc_real = pd.Series(0.0, index=ghi.index)
    P_ac_gen = pd.Series(0.0, index=ghi.index)

    P_loss_bt_dc = pd.Series(0.0, index=ghi.index)
    P_loss_bt_ac = pd.Series(0.0, index=ghi.index)
    P_loss_inv = pd.Series(0.0, index=ghi.index)
    P_loss_trafos = pd.Series(0.0, index=ghi.index)
    P_loss_mt_interconexion = pd.Series(0.0, index=ghi.index)

    # 1. Modelado por Centro de Transformación (CT)
    potencia_nodo_ct1 = pd.Series(0.0, index=ghi.index)

    for centro in ["1", "2"]:
        potencia_inv_ct = pd.Series(0.0, index=ghi.index)

        for inv_id, datos in CONFIG_PLANTA.items():
            if inv_id[0] == centro:
                P_inv, P_in_DC, P_out_AC, Per_inv_dc, Per_inv_ac = inversor(
                    gti, Tamb, inv_id
                )

                # Acumulación de potencia DC real de entrada y generación AC
                P_in_dc_real += P_in_DC
                potencia_inv_ct += P_inv

                # Pérdidas del subsistema de Baja Tensión (BT) e Inversor
                P_loss_bt_dc += Per_inv_dc
                P_loss_bt_ac += Per_inv_ac
                P_loss_inv += P_in_DC - P_out_AC

        P_ac_gen += potencia_inv_ct

        # Pérdidas dinámicas en transformadores de potencia
        loss_trafo = perdidas_trafo_dinamico(potencia_inv_ct, Tamb)
        P_loss_trafos += loss_trafo

        potencia_mt_ct = (potencia_inv_ct - loss_trafo).clip(lower=0.0)

        # Pérdidas en tramo de Media Tensión (CT2 -> CT1)
        if centro == "2":
            loss_mt_ct2 = perdidas_media_tension(
                potencia_mt_ct,
                Vac=31500,
                cable=120,
                distancia_km=0.180,
                Tamb=Tamb,
            )
            P_loss_mt_interconexion += loss_mt_ct2
            potencia_nodo_ct1 += potencia_mt_ct - loss_mt_ct2
        else:
            potencia_nodo_ct1 += potencia_mt_ct

    # 2. Pérdidas en evacuación de Media Tensión (CT1 -> Punto de Interconexión)
    P_loss_mt_evacuacion = perdidas_media_tension(
        potencia_nodo_ct1,
        Vac=31500,
        cable=240,
        distancia_km=0.498,
        Tamb=Tamb,
    )

    P_loss_mt_total = P_loss_mt_interconexion + P_loss_mt_evacuacion

    # Potencia neta inyectada (W)
    P_neta_w = (
        (potencia_nodo_ct1 - P_loss_mt_evacuacion)
        .clip(lower=0.0)
        .clip(upper=10000000.0)
    )

    # Pérdidas brutas totales del sistema desde la entrada DC (W)
    P_loss_total = (
        P_loss_bt_dc + P_loss_bt_ac + P_loss_inv + P_loss_trafos + P_loss_mt_total
    )

    # Consolidación de resultados
    df_resultados = pd.DataFrame(
        {
            "GTI_Wm2": gti,
            "P_In_DC_Real_W": P_in_dc_real,
            "P_AC_Gen_W": P_ac_gen,
            "P_Neta_W": P_neta_w,
            "P_Loss_BT_DC_W": P_loss_bt_dc,
            "P_Loss_BT_AC_W": P_loss_bt_ac,
            "P_Loss_Inversor_W": P_loss_inv,
            "P_Loss_Trafo_W": P_loss_trafos,
            "P_Loss_MT_W": P_loss_mt_total,
            "P_Loss_Total_W": P_loss_total,
        }
    )

    return df_resultados
