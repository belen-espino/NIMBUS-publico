"""
Script de ASISTENCIA PARA LA DOCUMENTACIÓN del site-adaptation.

Este script NO es el que se usa en el modelo de producción (ese es el que
implementa el ajuste cuadrático de un parámetro, `aplicar_ajuste_cuadratico`
en planta_completa_ajuste_lineal.py). Este script reconstruye el ajuste
LINEAL (a, b) tal como se probó originalmente, generando explícitamente
las DOS variantes que se describen en la sección "Primer ajuste" e
"Intentos de corrección de los efectos de borde" de la documentación:

  1) Ajuste lineal SIN corregir el clipping: Pa = a*Po + b, truncando
     solamente los negativos residuales. Es el primer intento: muestra el
     problema de la meseta de saturación por debajo de la capacidad real.

  2) Ajuste lineal CON PARCHES (fijado de capacidad): igual que el
     anterior, pero además fija Pa = capacidad_kw en los instantes en que
     el modelo ya está en su techo de capacidad, en vez de aplicar la
     recta ahí. Resuelve la meseta pero introduce la discontinuidad que
     se documenta como defecto estructural.

El objetivo de correr este script es únicamente generar las figuras y
métricas de esas dos secciones de la documentación (los ajustes ya
calibrados a=0.963164, b=-156.899795 se recalculan igual acá para que las
figuras sean reproducibles a partir de los datos).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA


import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from modelo_planta.planta_completa import planta_completa
from recurso_solar.utils.utils_general import calcular_metricas, plot_scatter_histograma

# Capacidad AC de referencia [kW] para la variante "con parches". Se deja
# como constante fija a modo de ejemplo/documentación; el valor real usado
# en el ajuste con parches es el detectado empíricamente en la Sección 3A
# (capacidad_modelo_kw), igual que se hizo originalmente.
CAPACIDAD_AC_KW = 10000.0


def aplicar_ajuste_lineal_sin_parche(potencia_modelada,
                                     a,
                                     b,
                                     truncar_negativos=True):
    """Variante (1): ajuste lineal SIN ninguna corrección de borde salvo el
    truncado de negativos residuales. Es el primer ajuste tal como se
    calibró originalmente, sin ninguna regla adicional:

        Pa = a * Po + b

    Al aplicarse sobre instantes en que Po ya está en su techo de
    capacidad, esta recta produce una meseta de saturación DESPLAZADA
    (a*capacidad + b), por debajo del valor real de capacidad de la
    planta -> es el problema documentado en "Primer ajuste"."""
    corregida = a * potencia_modelada + b
    if truncar_negativos:
        corregida = corregida.clip(lower=0)
    return corregida


def aplicar_ajuste_lineal_con_parche(
    potencia_modelada,
    a,
    b,
    capacidad_kw=CAPACIDAD_AC_KW,
    tolerancia_capacidad_kw=0.0,
    truncar_negativos=True,
):
    """Variante (2): el mismo ajuste lineal, pero con el parche que se
    probó para corregir la meseta desplazada: en los instantes en que la
    potencia modelada ya está en (o por encima de) el umbral de
    capacidad, la potencia corregida se fija directamente en
    `capacidad_kw` en vez de aplicar la recta ahí.

    Esto resuelve la meseta desplazada, pero introduce la discontinuidad
    que se documenta como defecto estructural en "Intentos de corrección
    de los efectos de borde": justo en el umbral, la función de
    corrección salta de un régimen (recta) a otro (constante)."""
    umbral_capacidad = capacidad_kw - tolerancia_capacidad_kw
    mask_capacidad = potencia_modelada >= umbral_capacidad
    corregida = a * potencia_modelada + b
    corregida = corregida.where(~mask_capacidad, capacidad_kw)
    if truncar_negativos:
        corregida = corregida.clip(lower=0)
    return corregida


def main():
    # =============================================================================
    # 1. CONFIGURACIÓN DE RUTAS DE ACCESO Y CARGA DE REGISTROS A EXCLUIR
    # =============================================================================
    ruta_ghi_ct1 = rutas.DATOS_PROCESADOS / "GHI_filtrada_completada_CT1.csv"
    ruta_ghi_ct2 = rutas.DATOS_PROCESADOS / "GHI_filtrada_completada_CT2.csv"
    ruta_temp = rutas.TEMPERATURAS
    ruta_potencia = rutas.DATOS_PROCESADOS / "potencia_activa_exportada.csv"
    ruta_eliminados = rutas.DATOS_PROCESADOS / "eliminados_bandas_v3.csv"

    df_eliminados = pd.read_csv(ruta_eliminados, index_col=0)
    idx_eliminados = pd.to_datetime(df_eliminados.index)

    # =============================================================================
    # 2. CARGA Y HOMOGENIZACIÓN DE SERIES TEMPORALES
    # =============================================================================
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

    df_temp = pd.read_csv(ruta_temp, index_col=0)
    df_temp.index = pd.to_datetime(df_temp.index)

    # CORRECCIÓN DE TEMPERATURA PROMEDIO
    temp1 = df_temp[f"{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)"]
    temp2 = df_temp[f"{NOMBRE_PLANTA} - Meteo CT2 - METEO TEMPERATURA AMBIENTE (ºC)"]

    temp1.loc[temp1 == 0] = np.nan
    temp2.loc[temp2 == 0] = np.nan

    temp = np.nanmean([temp1, temp2], axis=0)

    temp = pd.Series(
        np.nanmean([temp1, temp2], axis=0),
        index=temp1.index,
    )
    temp.dropna(inplace=True)
    temp = temp.resample("10min", label="right", closed="right").mean()

    temp.name = "Temp_promedio_CT1_CT2"

    idx_comun = ghi.index.intersection(temp.index)
    ghi = ghi.loc[idx_comun]
    temp = temp.loc[idx_comun]

    # --- Filtro: descartar instantes con GHI>0 y temperatura faltante ---
    mask_excluir = (ghi > 0) & temp.isna()
    idx_temp_faltante = ghi.index[mask_excluir]

    n_excluidos = len(idx_temp_faltante)
    print(f"[!] Excluyendo {n_excluidos} de {len(ghi)} registros con GHI>0 "
          f"y temperatura faltante ({100*n_excluidos/len(ghi):.2f} %)")

    ghi = ghi.drop(labels=idx_temp_faltante, errors="ignore")
    temp = temp.drop(labels=idx_temp_faltante, errors="ignore")

    df_pot = pd.read_csv(ruta_potencia, index_col=0)
    df_pot.index = pd.to_datetime(df_pot.index)
    df_pot = df_pot.drop(labels=idx_eliminados, errors="ignore")
    pot = df_pot[f"{NOMBRE_PLANTA} - Meter Satec PPC - POTENCIA ACTIVA EXPORTADA (kW)"]
    pot = pot.drop(index=idx_eliminados, errors='ignore')
    pot = pot.resample('10min', label='right', closed='right').mean()

    # =============================================================================
    # 3. EJECUCIÓN DEL MODELO Y SINCRONIZACIÓN
    # =============================================================================
    ghi_input = ghi.to_frame() if isinstance(ghi, pd.Series) else ghi
    for ini, fin in [("2023-05-22", "2023-05-28"),
                     ("2024-05-02", "2024-05-06")]:
        ventana_temp = temp.loc[ini:fin]
        n_nan = int(ventana_temp.isna().sum())
        print(f"\n=== Temp {ini} a {fin}: {len(ventana_temp)} registros, "
              f"{n_nan} NaN ({100*n_nan/len(ventana_temp):.1f} %) ===")
        print(ventana_temp.describe())
    df_res_planta = planta_completa(ghi_input, temp.squeeze())

    pac = df_res_planta["P_Neta_W"] / 1000.0  # [kW]

    pot = pot.squeeze()
    pac = pac.squeeze()

    idx_sincro = pot.index.intersection(pac.index)

    df_sincro = pd.concat(
        {
            "pot": pot.loc[idx_sincro],
            "pac": pac.loc[idx_sincro]
        }, axis=1).dropna()

    pot_filtrada = df_sincro["pot"]
    pac_filtrada = df_sincro["pac"]
    idx_limpio = df_sincro.index

    gti = df_res_planta.loc[idx_limpio, "GTI_Wm2"]

    # =============================================================================
    # 3A. DETECCIÓN EMPÍRICA DE LOS TECHOS DE CAPACIDAD (MODELO Y MEDIDA)
    # =============================================================================
    def _detectar_techo(serie, nombre, margen_relativo=0.001):
        """Techo de capacidad = máximo observado de la serie. Se abandonó el
        heurístico de 'valor más frecuente' porque la salida de planta_completa
        no se satura en un valor constante (varía punto a punto cerca del
        techo por temperatura/GTI), así que ningún valor cerca del máximo se
        repite de forma confiable; en cambio, un puñado de ceros residuales de
        borde (amanecer/atardecer) SÍ se repiten y terminaban ganando la moda.
        """
        techo = float(serie.max())
        umbral = techo * (1 - margen_relativo)
        n_cerca_del_techo = int((serie >= umbral).sum())
        print(f"\n--- Techo detectado en {nombre} ---")
        print(f"Máximo de la serie (= techo adoptado): {techo:.6f} kW")
        print(f"Registros a menos del {margen_relativo:.1%} del máximo: "
              f"{n_cerca_del_techo} de {len(serie)} "
              f"({100.0 * n_cerca_del_techo / len(serie):.3f} %)")
        return techo

    print("\n=======================================================")
    print("DETECCIÓN EMPÍRICA DE LOS TECHOS DE CAPACIDAD")
    print("=======================================================")
    capacidad_modelo_kw = _detectar_techo(pac_filtrada,
                                          "P modelada (inversores)")
    capacidad_medida_kw = _detectar_techo(pot_filtrada,
                                          "P medida (exportación a red)")

    if not math.isclose(capacidad_modelo_kw, capacidad_medida_kw,
                        rel_tol=1e-4):
        print(
            f"\n[NOTA] Los dos techos difieren (modelo={capacidad_modelo_kw:.3f} kW, "
            f"medida={capacidad_medida_kw:.3f} kW) -> tiene sentido, son límites "
            "físicos distintos (capacidad AC de inversores vs. límite de "
            "exportación/conexión a red). Se usa cada uno donde corresponde.")

    metricas_planta = calcular_metricas(pot_filtrada, pac_filtrada)

    print("\n=======================================================")
    print("MÉTRICAS PLANTA: DATOS MEDIDOS VS MODELO (SIN AJUSTAR)")
    print("=======================================================")
    for k, v in metricas_planta.items():
        print(f"{k}: {v:.6f}")

    # =============================================================================
    # 3B. EXCLUSIÓN DE REGISTROS CON POTENCIA MEDIDA TOPEADA (SOLO CALIBRACIÓN)
    # =============================================================================
    TOLERANCIA_TOPE_KW = 0.0

    umbral_topeado = capacidad_medida_kw - TOLERANCIA_TOPE_KW
    mask_topeado = pot_filtrada >= umbral_topeado

    n_total_sincro = len(pot_filtrada)
    n_topeados = int(mask_topeado.sum())

    print("\n=======================================================")
    print("EXCLUSIÓN DE REGISTROS CON POTENCIA MEDIDA TOPEADA (CALIBRACIÓN)")
    print("=======================================================")
    print(f"Umbral de topeado: P medida >= {umbral_topeado:.3f} kW")
    print(
        f"Registros topeados: {n_topeados} de {n_total_sincro} "
        f"({100.0 * n_topeados / n_total_sincro:.3f} % del total sincronizado)"
    )
    print(
        f"Registros disponibles para calibrar: {n_total_sincro - n_topeados}")

    pot_calibracion = pot_filtrada.loc[~mask_topeado]
    pac_calibracion = pac_filtrada.loc[~mask_topeado]

    # =============================================================================
    # 4. AJUSTE LINEAL (a, b) CON VALIDACIÓN CRUZADA
    # =============================================================================
    # Pa = a*Po + b, calibrado por cuadrados mínimos ordinarios sobre
    # pac_calibracion (X) / pot_calibracion (y). Se usa el mismo esquema de
    # K=5 folds aleatorios que en el resto del trabajo, solo para verificar
    # estabilidad; el (a, b) final se calibra sobre todo el conjunto de
    # calibración disponible (sin los topeados de la Sección 3B).
    N_SPLITS = 5
    RANDOM_STATE = 42

    X_calibracion = pac_calibracion.to_numpy().reshape(-1, 1)
    y_calibracion = pot_calibracion.to_numpy()

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    a_folds = []
    b_folds = []
    rmse_folds = []
    mbe_folds = []

    print("\n=======================================================")
    print(f"VALIDACIÓN CRUZADA ({N_SPLITS} GRUPOS ALEATORIOS, SIN TOPEADOS)")
    print("=======================================================")

    for i, (idx_train, idx_test) in enumerate(kf.split(X_calibracion),
                                              start=1):
        X_train, y_train = X_calibracion[idx_train], y_calibracion[idx_train]
        X_test, y_test = X_calibracion[idx_test], y_calibracion[idx_test]

        reg_fold = LinearRegression()
        reg_fold.fit(X_train, y_train)
        a_i = float(reg_fold.coef_[0])
        b_i = float(reg_fold.intercept_)

        y_pred_test = reg_fold.predict(X_test)
        rmse_i = float(np.sqrt(np.mean((y_pred_test - y_test)**2)))
        mbe_i = float(np.mean(y_pred_test - y_test))

        a_folds.append(a_i)
        b_folds.append(b_i)
        rmse_folds.append(rmse_i)
        mbe_folds.append(mbe_i)

        print(f"Fold {i}: a = {a_i:.6f}  b = {b_i:.6f}  |  "
              f"RMSE_test = {rmse_i:.3f} kW  MBE_test = {mbe_i:.3f} kW")

    a_folds = np.array(a_folds)
    b_folds = np.array(b_folds)

    print(
        f"\nPromedio entre folds -> a = {a_folds.mean():.6f} (+/- {a_folds.std():.6f}), "
        f"b = {b_folds.mean():.6f} (+/- {b_folds.std():.6f})")
    print(f"RMSE_test promedio = {np.mean(rmse_folds):.3f} kW  |  "
          f"MBE_test promedio = {np.mean(mbe_folds):.3f} kW")

    reg_final = LinearRegression()
    reg_final.fit(X_calibracion, y_calibracion)
    a_final = float(reg_final.coef_[0])
    b_final = float(reg_final.intercept_)

    print("\n=======================================================")
    print("PARÁMETROS FINALES DEL AJUSTE LINEAL")
    print("=======================================================")
    print(f"a = {a_final:.6f}")
    print(f"b = {b_final:.6f}")
    print(f"Pa = {a_final:.6f} * Po + {b_final:.6f}")

    # =============================================================================
    # 5. APLICACIÓN DE LAS DOS VARIANTES DEL AJUSTE (SIN Y CON PARCHE)
    # =============================================================================
    # Ambas variantes parten de los MISMOS (a_final, b_final) calibrados
    # arriba: la única diferencia es cómo se trata el instante en que el
    # modelo ya está en su techo de capacidad.
    pac_corregida_sin_parche = aplicar_ajuste_lineal_sin_parche(
        pac_filtrada, a_final, b_final, truncar_negativos=True)

    pac_corregida_con_parche = aplicar_ajuste_lineal_con_parche(
        pac_filtrada,
        a_final,
        b_final,
        capacidad_kw=capacidad_modelo_kw,
        tolerancia_capacidad_kw=capacidad_modelo_kw * 0.005,
        truncar_negativos=True,
    )

    n_negativas_antes = int((pac_filtrada < 0).sum())
    n_negativas_sin_parche = int(((a_final * pac_filtrada + b_final)
                                  < 0).sum())
    n_negativas_con_parche = int((aplicar_ajuste_lineal_con_parche(
        pac_filtrada,
        a_final,
        b_final,
        capacidad_kw=capacidad_modelo_kw,
        tolerancia_capacidad_kw=TOLERANCIA_TOPE_KW,
        truncar_negativos=False,
    ) < 0).sum())

    print("\n=======================================================")
    print("VERIFICACIÓN DE POTENCIAS NEGATIVAS (ANTES DE TRUNCAR)")
    print("=======================================================")
    print(
        f"Registros con P modelada < 0 (antes del ajuste):                  {n_negativas_antes}"
    )
    print(
        f"Registros con P corregida < 0 (variante sin parche, antes de truncar): {n_negativas_sin_parche}"
    )
    print(
        f"Registros con P corregida < 0 (variante con parche, antes de truncar): {n_negativas_con_parche}"
    )
    print(
        "\nEn ambas variantes se truncan a 0 estos valores residuales del "
        "extremo inferior (amanecer/atardecer, ver diagnóstico 5B); el parche "
        "de la Sección 5 solo modifica el comportamiento en el TECHO de "
        "capacidad, no en el origen.")

    # Sanity check de continuidad en el techo, para las dos variantes: cuánto
    # vale la corrección justo en el máximo de la serie modelada.
    po_max_obs = float(pac_filtrada.max())
    pa_max_sin_parche = a_final * po_max_obs + b_final
    pa_max_con_parche = (capacidad_modelo_kw if po_max_obs
                         >= (capacidad_modelo_kw -
                             TOLERANCIA_TOPE_KW) else a_final * po_max_obs +
                         b_final)
    print(f"\nEn el máximo observado de P modelada ({po_max_obs:.3f} kW, "
          f"techo de capacidad = {capacidad_modelo_kw:.3f} kW):")
    print(
        f"  Variante SIN parche -> Pa = {pa_max_sin_parche:.3f} kW "
        f"(meseta desplazada, diferencia: {pa_max_sin_parche - po_max_obs:+.3f} kW)"
    )
    print(
        f"  Variante CON parche -> Pa = {pa_max_con_parche:.3f} kW "
        f"(fijada en el techo real, diferencia: {pa_max_con_parche - po_max_obs:+.3f} kW)"
    )

    # =============================================================================
    # 5B. DIAGNÓSTICO DE LOS REGISTROS CON POTENCIA CORREGIDA NEGATIVA (SIN PARCHE)
    # =============================================================================
    # Se hace sobre la variante sin parche porque el parche no afecta el
    # extremo inferior: el patrón de negativos es idéntico en ambas.
    n_total = len(pac_filtrada)
    pac_cruda_sin_parche = a_final * pac_filtrada + b_final
    idx_negativas = pac_cruda_sin_parche[pac_cruda_sin_parche < 0].index
    idx_resto = pac_cruda_sin_parche.index.difference(idx_negativas)

    fraccion_negativas = 100.0 * n_negativas_sin_parche / n_total

    print("\n=======================================================")
    print("DIAGNÓSTICO: REGISTROS CON POTENCIA CORREGIDA NEGATIVA")
    print("=======================================================")
    print(
        f"Registros con corrección negativa: {n_negativas_sin_parche} de {n_total} "
        f"({fraccion_negativas:.3f} % del total)")

    if n_negativas_sin_parche > 0:
        gti_negativas = gti.loc[idx_negativas]
        gti_resto = gti.loc[idx_resto]

        print("\nGTI en los registros con corrección negativa [W/m²]:")
        print(f"  media   = {gti_negativas.mean():.2f}")
        print(f"  mediana = {gti_negativas.median():.2f}")
        print(f"  p90     = {gti_negativas.quantile(0.90):.2f}")
        print(f"  máximo  = {gti_negativas.max():.2f}")

        print("\nGTI en el resto de los registros [W/m²]:")
        print(f"  media   = {gti_resto.mean():.2f}")
        print(f"  mediana = {gti_resto.median():.2f}")

        UMBRAL_GTI = 100.0
        frac_negativas_bajo_umbral = 100.0 * (gti_negativas
                                              < UMBRAL_GTI).mean()
        frac_total_bajo_umbral = 100.0 * (gti < UMBRAL_GTI).mean()

        print(
            f"\n% de los registros negativos con GTI < {UMBRAL_GTI:.0f} W/m²: "
            f"{frac_negativas_bajo_umbral:.1f} %")
        print(
            f"% del total de registros con GTI < {UMBRAL_GTI:.0f} W/m²:      "
            f"{frac_total_bajo_umbral:.1f} %")

    n_pot_negativa = int((pot_filtrada < 0).sum())
    print(
        f"\nRegistros con potencia MEDIDA negativa (posible autoconsumo nocturno): "
        f"{n_pot_negativa} de {n_total} ({100.0 * n_pot_negativa / n_total:.3f} %)"
    )

    # Métricas de las dos variantes, para comparar contra las de la Sección 3
    metricas_sin_parche = calcular_metricas(pot_filtrada,
                                            pac_corregida_sin_parche)
    metricas_con_parche = calcular_metricas(pot_filtrada,
                                            pac_corregida_con_parche)

    print("\n=======================================================")
    print("MÉTRICAS: AJUSTE LINEAL SIN CORREGIR CLIPPING")
    print("=======================================================")
    for k, v in metricas_sin_parche.items():
        print(f"{k}: {v:.6f}")

    print("\n=======================================================")
    print("MÉTRICAS: AJUSTE LINEAL CON PARCHES (DISCONTINUIDAD)")
    print("=======================================================")
    for k, v in metricas_con_parche.items():
        print(f"{k}: {v:.6f}")

    # =============================================================================
    # 6. VISUALIZACIÓN GRÁFICA: ANTES / SIN CORREGIR CLIPPING / CON PARCHES
    # =============================================================================
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=True, sharey=True)

    x_data = pot_filtrada.to_numpy()
    y_antes = pac_filtrada.to_numpy()
    y_sin_parche = pac_corregida_sin_parche.to_numpy()
    y_con_parche = pac_corregida_con_parche.to_numpy()

    axes[0].scatter(x_data, y_antes, s=4, color="darkblue", alpha=0.4)
    axes[1].scatter(x_data, y_sin_parche, s=4, color="darkorange", alpha=0.4)
    axes[2].scatter(x_data, y_con_parche, s=4, color="darkgreen", alpha=0.4)

    val_min = min(x_data.min(), y_antes.min(), y_sin_parche.min(),
                  y_con_parche.min())
    val_max = max(x_data.max(), y_antes.max(), y_sin_parche.max(),
                  y_con_parche.max())

    titulos = [
        "Antes del ajuste",
        "Ajuste lineal\n(sin corregir clipping)",
        "Ajuste lineal + parches\n(discontinuidad)",
    ]

    for ax, titulo in zip(axes, titulos):
        ax.plot(
            [val_min, val_max],
            [val_min, val_max],
            "r--",
            alpha=0.75,
            linewidth=1.5,
            label="Línea 1:1",
        )
        ax.axhline(
            capacidad_modelo_kw,
            color="gray",
            linestyle=":",
            linewidth=1.2,
            label=f"Techo capacidad ({capacidad_modelo_kw:.0f} kW)",
        )
        ax.set_xlabel("P medida [kW]")
        ax.set_title(titulo)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=8)

    axes[0].set_ylabel("P modelo [kW]")
    fig.suptitle(
        "Diagrama de Dispersión: Potencia Medida vs. Modelo — ajuste lineal, dos variantes"
    )
    plt.tight_layout()
    plt.show()
    plt.rcParams.update({
        'font.size': 13,
        'axes.labelsize': 15,
        'xtick.labelsize': 13,
        'ytick.labelsize': 13,
        'legend.fontsize': 13,
    })
    # Figuras por separado para poner en la tesis:
    print('Antes del ajuste)')
    # plt.figure(figsize=(8, 6))
    # plt.scatter(x_data, y_antes, s=2, alpha=0.4, color='darkblue')
    # plt.plot([val_min, val_max], [val_min, val_max],
    #          "r--",
    #          alpha=0.75,
    #          linewidth=1.5,
    #          label="1:1")
    # plt.xlabel("P medida [kW]")
    # plt.ylabel("P modelo [kW]")
    # plt.grid(alpha=0.4)
    # plt.legend()
    # plt.show()
    print('Ajuste lineal sin corregir clipping')
    plot_scatter_histograma(x_data,
                            y_sin_parche,
                            xlabel="P medida (kW)",
                            ylabel="P modelo (kW)")
    # plt.figure(figsize=(8, 6))
    # plt.scatter(x_data, y_sin_parche, s=2, alpha=0.4, color='darkblue')
    # plt.plot([val_min, val_max], [val_min, val_max],
    #          "r--",
    #          alpha=0.75,
    #          linewidth=1.5,
    #          label="1:1")
    # plt.xlabel("P medida [kW]")
    # plt.ylabel("P modelo [kW]")
    # plt.grid(alpha=0.4)
    # plt.legend()
    # plt.show()

    print('Ajuste lineal con parches (discontinuidad)')
    plot_scatter_histograma(x_data,
                            y_con_parche,
                            xlabel="P medida (kW)",
                            ylabel="P modelo (kW)")
    # plt.figure(figsize=(8, 6))
    # plt.scatter(x_data, y_con_parche, s=2, alpha=0.4, color='darkblue')
    # plt.plot([val_min, val_max], [val_min, val_max],
    #          "r--",
    #          alpha=0.75,
    #          linewidth=1.5,
    #          label="1:1")
    # plt.xlabel("P medida [kW]")
    # plt.ylabel("P modelo [kW]")
    # plt.grid(alpha=0.4)
    # plt.legend()
    plt.show()

    raise SystemExit(
        "Fin de la ejecución del script de asistencia para la documentación")
    # Figura opcional adicional: zoom sobre la zona del techo, para que se
    # vea con claridad la meseta desplazada (variante 1) vs. la
    # discontinuidad (variante 2). Útil como figura de detalle en la
    # documentación.
    margen_zoom = 0.06 * capacidad_modelo_kw
    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)

    for ax, y_data, titulo, color in zip(
            axes2,
        [y_sin_parche, y_con_parche],
        [
            "Sin corregir clipping\n(meseta desplazada)",
            "Con parches\n(discontinuidad)"
        ],
        ["darkorange", "darkgreen"],
    ):
        ax.scatter(x_data, y_data, s=6, color=color, alpha=0.5)
        ax.axhline(capacidad_modelo_kw,
                   color="gray",
                   linestyle=":",
                   linewidth=1.2,
                   label="Techo capacidad real")
        ax.set_xlim(capacidad_modelo_kw - margen_zoom,
                    x_data.max() + margen_zoom / 4)
        ax.set_ylim(capacidad_modelo_kw - margen_zoom,
                    x_data.max() + margen_zoom / 4)
        ax.plot(
            [
                capacidad_modelo_kw - margen_zoom,
                x_data.max() + margen_zoom / 4
            ],
            [
                capacidad_modelo_kw - margen_zoom,
                x_data.max() + margen_zoom / 4
            ],
            "r--",
            alpha=0.75,
            linewidth=1.5,
            label="Línea 1:1",
        )
        ax.set_xlabel("P medida [kW]")
        ax.set_title(titulo)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=8)

    axes2[0].set_ylabel("P modelo [kW]")
    fig2.suptitle("Detalle en la zona del techo de capacidad")
    plt.tight_layout()
    plt.show()

    # =============================================================================
    # 7. CÁLCULO EXTERNO DE PÉRDIDAS ENERGÉTICAS ACUMULADAS (BASE STC)
    # =============================================================================
    DT_HORAS = 5.0 / 60.0
    P_STC = 13346.28
    G_STC = 1000.0

    df_loss = df_res_planta.loc[idx_limpio]

    e_stc_disp_kwh = (((df_loss["GTI_Wm2"] / G_STC) * P_STC) * DT_HORAS).sum()

    e_loss_bt_dc_kwh = (df_loss["P_Loss_BT_DC_W"] / 1000.0 * DT_HORAS).sum()
    e_loss_bt_ac_kwh = (df_loss["P_Loss_BT_AC_W"] / 1000.0 * DT_HORAS).sum()
    e_loss_inv_kwh = (df_loss["P_Loss_Inversor_W"] / 1000.0 * DT_HORAS).sum()
    e_loss_trafo_kwh = (df_loss["P_Loss_Trafo_W"] / 1000.0 * DT_HORAS).sum()
    e_loss_mt_kwh = (df_loss["P_Loss_MT_W"] / 1000.0 * DT_HORAS).sum()

    print("\n=======================================================")
    print("DESGLOSE ENERGÉTICO DE PÉRDIDAS ACUMULADAS (%)")
    print("=======================================================")
    print("--- Normalizado según IEC 61724 (Base Energía DC STC) ---")
    if e_stc_disp_kwh > 0:
        print(
            f"Perdida_BT_DC:     {(e_loss_bt_dc_kwh / e_stc_disp_kwh) * 100:.3f} %"
        )
        print(
            f"Perdida_BT_AC:     {(e_loss_bt_ac_kwh / e_stc_disp_kwh) * 100:.3f} %"
        )
        print(
            f"Perdida_Inversor:  {(e_loss_inv_kwh / e_stc_disp_kwh) * 100:.3f} %"
        )
        print(
            f"Perdida_Trafo:     {(e_loss_trafo_kwh / e_stc_disp_kwh) * 100:.3f} %"
        )
        print(
            f"Perdida_MT:        {(e_loss_mt_kwh / e_stc_disp_kwh) * 100:.3f} %"
        )

    # =============================================================================
    # 8. CÁLCULO DEL PERFORMANCE RATIO (PR) - LAS TRES VERSIONES
    # =============================================================================
    TIPO_VENTANA = "ano"
    PERIODO_EVALUAR = "2024"

    df_pr = pd.DataFrame(
        {
            "P_med": pot_filtrada,
            "P_mod": pac_filtrada,
            "P_mod_sin_parche": pac_corregida_sin_parche,
            "P_mod_con_parche": pac_corregida_con_parche,
            "GTI": gti,
        },
        index=idx_limpio,
    )
    df_pr = df_pr[df_pr["GTI"] >= 100.0]

    if TIPO_VENTANA == "dia":
        df_ventana = df_pr.loc[df_pr.index.strftime("%Y-%m-%d") ==
                               PERIODO_EVALUAR]
    elif TIPO_VENTANA == "mes":
        df_ventana = df_pr.loc[df_pr.index.strftime("%Y-%m") ==
                               PERIODO_EVALUAR]
    elif TIPO_VENTANA == "ano":
        df_ventana = df_pr.loc[df_pr.index.strftime("%Y") == PERIODO_EVALUAR]
    else:
        raise ValueError(
            "Tipo de ventana no válido. Use 'dia', 'mes' o 'ano'.")

    if df_ventana.empty:
        print(
            f"\n[ADVERTENCIA] No hay registros válidos para el periodo {PERIODO_EVALUAR}."
        )
    else:
        e_medida_kwh = (df_ventana["P_med"] * DT_HORAS).sum()
        e_modelo_kwh = (df_ventana["P_mod"] * DT_HORAS).sum()
        e_modelo_sin_parche_kwh = (df_ventana["P_mod_sin_parche"] *
                                   DT_HORAS).sum()
        e_modelo_con_parche_kwh = (df_ventana["P_mod_con_parche"] *
                                   DT_HORAS).sum()
        irradiacion_kwh_m2 = ((df_ventana["GTI"] / G_STC) * DT_HORAS).sum()
        e_teorica_kwh = irradiacion_kwh_m2 * P_STC

        pr_medido = (e_medida_kwh / e_teorica_kwh) * 100.0
        pr_sin_ajustar = (e_modelo_kwh / e_teorica_kwh) * 100.0
        pr_sin_parche = (e_modelo_sin_parche_kwh / e_teorica_kwh) * 100.0
        pr_con_parche = (e_modelo_con_parche_kwh / e_teorica_kwh) * 100.0

        error_pr_sin_ajustar = (
            (pr_sin_ajustar - pr_medido) / pr_medido) * 100.0
        error_pr_sin_parche = ((pr_sin_parche - pr_medido) / pr_medido) * 100.0
        error_pr_con_parche = ((pr_con_parche - pr_medido) / pr_medido) * 100.0

        print("\n=======================================================")
        print(
            f"ANÁLISIS DE PERFORMANCE RATIO (PR) - VENTANA: {PERIODO_EVALUAR}")
        print("=======================================================")
        print(
            f"Registros analizados (5 min, GTI >= 100 W/m²): {len(df_ventana)}"
        )
        print(
            f"Irradiación equivalente (H_i):     {irradiacion_kwh_m2:.3f} kWh/m²"
        )
        print(f"Energía Medida Generada:           {e_medida_kwh:.2f} kWh")
        print(f"Energía Modelo (sin ajustar):      {e_modelo_kwh:.2f} kWh")
        print(
            f"Energía Modelo (sin corregir clip): {e_modelo_sin_parche_kwh:.2f} kWh"
        )
        print(
            f"Energía Modelo (con parches):      {e_modelo_con_parche_kwh:.2f} kWh"
        )
        print(f"Energía Teórica Esperada (STC):    {e_teorica_kwh:.2f} kWh")
        print(f"PR Medido (Planta real):           {pr_medido:.2f} %")
        print(f"PR (sin ajustar):                  {pr_sin_ajustar:.2f} %")
        print(f"PR (sin corregir clipping):        {pr_sin_parche:.2f} %")
        print(f"PR (con parches):                  {pr_con_parche:.2f} %")
        print(
            f"Error relativo de PR (sin ajustar):       {error_pr_sin_ajustar:.2f} %"
        )
        print(
            f"Error relativo de PR (sin corregir clip): {error_pr_sin_parche:.2f} %"
        )
        print(
            f"Error relativo de PR (con parches):       {error_pr_con_parche:.2f} %"
        )


if __name__ == "__main__":
    main()
