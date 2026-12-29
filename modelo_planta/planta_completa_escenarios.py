import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas

from modelo_planta.inversor_completo import inversor, CONFIG_PLANTA
from recurso_solar.modelo_gti import modelar_gti
import pandas as pd
import numpy as np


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


def planta_completa(ghi_input, Tamb):
    """Calcula la potencia neta de la planta fotovoltaica y determina el desglose

    de pérdidas energéticas brutas instantáneas en vatios (W) a partir de la
    potencia DC de entrada a los inversores.

    Soporta entradas globales (monocolumna) y escenarios distribuidos por
    inversor (multicolumna, dict o escalares).

    Parameters:
    -----------
    ghi_input : float, pd.Series, pd.DataFrame o dict
        Irradiancia Global Horizontal (GHI [W/m²]).
    Tamb : float o pd.Series
        Temperatura ambiente instantánea (°C).

    Returns:
    --------
    df_resultados : pd.DataFrame o dict
        DataFrame o estructura de datos con las series temporales de potencias
        y pérdidas brutas por subsistema expresadas en W.
    """
    # Determinación del índice temporal o dimensión de entrada
    if isinstance(ghi_input, (pd.Series, pd.DataFrame)):
        idx = ghi_input.index
        es_escalar = False
    elif isinstance(ghi_input, dict):
        primer_valor = next(iter(ghi_input.values()))
        idx = (
            primer_valor.index
            if isinstance(primer_valor, (pd.Series, pd.DataFrame))
            else None
        )
        es_escalar = idx is None
    else:
        idx = None
        es_escalar = True

    # --- Filtro: descartar instantes con GHI>0 y temperatura faltante ---
    # Solo aplica en el caso de series temporales (no escalar) y cuando Tamb
    # es una serie (si es un escalar constante, no hay "instante faltante" que filtrar).
    if not es_escalar and isinstance(Tamb, pd.Series):
        # Serie representativa de GHI para detectar instantes diurnos (GHI>0),
        # independientemente de si ghi_input es Series, DataFrame o dict
        if isinstance(ghi_input, pd.Series):
            ghi_repr = ghi_input
        elif isinstance(ghi_input, pd.DataFrame):
            cols_datos = [
                c
                for c in ghi_input.columns
                if c.lower() not in ["fecha", "datetime", "time", "timestamp", "date"]
            ]
            ghi_repr = (
                ghi_input[cols_datos].max(axis=1)
                if cols_datos
                else ghi_input.iloc[:, 0]
            )
        elif isinstance(ghi_input, dict):
            series_dict = {
                k: v for k, v in ghi_input.items() if isinstance(v, pd.Series)
            }
            ghi_repr = (
                pd.concat(series_dict.values(), axis=1).max(axis=1)
                if series_dict
                else None
            )
        else:
            ghi_repr = None

        if ghi_repr is not None:
            idx_comun = idx.intersection(Tamb.index)
            ghi_repr_comun = ghi_repr.loc[idx_comun]
            Tamb_comun = Tamb.loc[idx_comun]

            mask_excluir = (ghi_repr_comun > 0) & Tamb_comun.isna()
            idx_temp_faltante = idx_comun[mask_excluir]

            n_excluidos = len(idx_temp_faltante)
            if n_excluidos > 0:
                print(
                    f"[!] Excluyendo {n_excluidos} de {len(idx_comun)} registros con "
                    f"GHI>0 y temperatura faltante ({100*n_excluidos/len(idx_comun):.2f} %)"
                )

            idx = idx.difference(idx_temp_faltante)
            Tamb = Tamb.drop(labels=idx_temp_faltante, errors="ignore")

            if isinstance(ghi_input, (pd.Series, pd.DataFrame)):
                ghi_input = ghi_input.drop(labels=idx_temp_faltante, errors="ignore")
            elif isinstance(ghi_input, dict):
                ghi_input = {
                    k: (
                        v.drop(labels=idx_temp_faltante, errors="ignore")
                        if isinstance(v, pd.Series)
                        else v
                    )
                    for k, v in ghi_input.items()
                }

    # Inicialización de vectores/acumuladores en Vatios (W)
    if es_escalar:
        P_in_dc_real = 0.0
        P_ac_gen = 0.0
        P_loss_trafos = 0.0
        P_loss_mt_interconexion = 0.0
        P_loss_bt_dc = 0.0
        P_loss_bt_ac = 0.0
        P_loss_inv = 0.0
        potencia_nodo_ct1 = 0.0
    else:
        P_in_dc_real = pd.Series(0.0, index=idx)
        P_ac_gen = pd.Series(0.0, index=idx)
        P_loss_trafos = pd.Series(0.0, index=idx)
        P_loss_mt_interconexion = pd.Series(0.0, index=idx)
        P_loss_bt_dc = pd.Series(0.0, index=idx)
        P_loss_bt_ac = pd.Series(0.0, index=idx)
        P_loss_inv = pd.Series(0.0, index=idx)
        potencia_nodo_ct1 = pd.Series(0.0, index=idx)

    gti_dict = {}

    # 1. Simulación y balance por cada Centro de Transformación (CT)
    for centro in ["1", "2"]:
        potencia_inv_ct = 0.0 if es_escalar else pd.Series(0.0, index=idx)

        for inv_id, datos in CONFIG_PLANTA.items():
            centro_id = inv_id[0]

            if centro_id == centro:
                # --- PREPARACIÓN DEL DATAFRAME DE GHI PARA MODELAR_GTI ---
                if isinstance(ghi_input, pd.DataFrame):
                    cols_datos = [
                        c
                        for c in ghi_input.columns
                        if c.lower()
                        not in [
                            "fecha",
                            "datetime",
                            "time",
                            "timestamp",
                            "date",
                        ]
                    ]

                    if len(cols_datos) == 1:
                        serie_ghi = ghi_input[cols_datos[0]]
                    elif inv_id in ghi_input.columns:
                        serie_ghi = ghi_input[inv_id]
                    elif len(cols_datos) > 0:
                        serie_ghi = ghi_input[cols_datos[0]]
                    else:
                        serie_ghi = ghi_input.iloc[:, 0]

                    ghi_df_inv = serie_ghi.to_frame(name="GHI(W/m2)")

                elif isinstance(ghi_input, dict):
                    if inv_id in ghi_input:
                        serie_ghi = ghi_input[inv_id]
                    else:
                        serie_ghi = next(iter(ghi_input.values()))

                    ghi_df_inv = (
                        serie_ghi.to_frame(name="GHI(W/m2)")
                        if isinstance(serie_ghi, pd.Series)
                        else pd.DataFrame({"GHI(W/m2)": serie_ghi})
                    )

                elif isinstance(ghi_input, pd.Series):
                    ghi_df_inv = ghi_input.to_frame(name="GHI(W/m2)")

                else:
                    ghi_df_inv = pd.DataFrame({"GHI(W/m2)": [ghi_input]})

                # --- MODELADO DE GTI ---
                gti_inv = modelar_gti(ghi_df_inv)

                if isinstance(gti_inv, pd.DataFrame) and "GTI_Wm2" in gti_inv.columns:
                    gti_serie = gti_inv["GTI_Wm2"]
                elif isinstance(gti_inv, pd.DataFrame):
                    gti_serie = gti_inv.iloc[:, 0]
                else:
                    gti_serie = gti_inv

                gti_dict[inv_id] = gti_serie

                # Simulación individual del inversor
                P_inv, P_in_DC, P_out_AC, Per_inv_dc, Per_inv_ac = inversor(
                    gti_inv, Tamb, inv_id
                )

                # Acumulación de potencia DC real y pérdidas
                P_in_dc_real += P_in_DC
                potencia_inv_ct += P_inv
                P_loss_bt_dc += Per_inv_dc
                P_loss_bt_ac += Per_inv_ac
                P_loss_inv += P_in_DC - P_out_AC

        # Generación bruta total en BT
        P_ac_gen += potencia_inv_ct

        # Pérdidas en transformadores
        loss_trafo = perdidas_trafo_dinamico(potencia_inv_ct, Tamb)
        P_loss_trafos += loss_trafo

        # Potencia a la salida del transformador (Lado MT)
        if es_escalar:
            potencia_mt_ct = max(0.0, potencia_inv_ct - loss_trafo)
        else:
            potencia_mt_ct = (potencia_inv_ct - loss_trafo).clip(lower=0.0)

        # Pérdidas de MT entre CT2 y nodo CT1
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

    # 2. Evacuación en Media Tensión (NODO CT1 -> Punto de Interconexión)
    P_loss_mt_evacuacion = perdidas_media_tension(
        potencia_nodo_ct1, Vac=31500, cable=240, distancia_km=0.498, Tamb=Tamb
    )

    P_loss_mt_total = P_loss_mt_interconexion + P_loss_mt_evacuacion

    # Potencia neta inyectada (W)
    if es_escalar:
        P_neta_w = min(max(0.0, potencia_nodo_ct1 - P_loss_mt_evacuacion), 10000000.0)
    else:
        P_neta_w = (
            (potencia_nodo_ct1 - P_loss_mt_evacuacion)
            .clip(lower=0.0)
            .clip(upper=10000000.0)
        )

    # Representación global de GTI
    if gti_dict:
        primer_gti = next(iter(gti_dict.values()))
        if isinstance(primer_gti, pd.Series):
            gti_global = pd.concat(gti_dict.values(), axis=1).mean(axis=1)
        else:
            gti_global = np.mean(list(gti_dict.values()))
    else:
        gti_global = 0.0

    # Pérdidas brutas totales del sistema desde la entrada DC (W)
    P_loss_total = (
        P_loss_bt_dc + P_loss_bt_ac + P_loss_inv + P_loss_trafos + P_loss_mt_total
    )

    # Consolidación de resultados exactamente con los mismos campos
    if es_escalar:
        df_resultados = {
            "GTI_Wm2": gti_global,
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
    else:
        df_resultados = pd.DataFrame(
            {
                "GTI_Wm2": gti_global,
                "P_In_DC_Real_W": P_in_dc_real,
                "P_AC_Gen_W": P_ac_gen,
                "P_Neta_W": P_neta_w,
                "P_Loss_BT_DC_W": P_loss_bt_dc,
                "P_Loss_BT_AC_W": P_loss_bt_ac,
                "P_Loss_Inversor_W": P_loss_inv,
                "P_Loss_Trafo_W": P_loss_trafos,
                "P_Loss_MT_W": P_loss_mt_total,
                "P_Loss_Total_W": P_loss_total,
            },
            index=idx,
        )

    return df_resultados
