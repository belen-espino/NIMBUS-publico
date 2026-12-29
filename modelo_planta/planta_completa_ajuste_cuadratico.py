import sys
from pathlib import Path

sys.path.insert(0,
                str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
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

# Potencia máxima de referencia [kW] para el ajuste cuadrático de un
# parámetro libre (ver más abajo). Por ahora se deja fija en 10 MW por
# indicación del tutor, aunque la detección empírica de la Sección 3A
# muestra que el techo real del modelo está algo por debajo (~9938 kW):
# revisar/actualizar si se confirma el dato de placa de los inversores.
PMAX_KW = 10000.0


def aplicar_ajuste_cuadratico(potencia_modelada,
                              c=-0.326629,
                              pmax=PMAX_KW,
                              truncar_negativos=True):
    """Ajuste de site-adaptation de UN parámetro libre (c), propuesto como
    alternativa al ajuste lineal (a, b) para evitar los parches manuales de
    truncar en 0 y fijar el techo de capacidad:

        Pa = Po * (1 + c * (1 - Po / Pmax))

    Por construcción, para cualquier valor de c:
      - Po = 0        -> Pa = 0
      - Po = Pmax     -> Pa = Pmax
    Además, para |c| < 1 (que es el caso en cualquier calibración razonable
    de este ajuste, dado el orden de magnitud del sesgo observado) la curva
    es no negativa en todo el rango [0, Pmax] sin necesidad de truncar nada
    a mano: si x = Po/Pmax, Pa/Pmax = x + c*x*(1-x), y x*(1-x) >= 0 en
    [0, 1]. truncar_negativos se deja como salvaguarda, no debería activarse
    nunca en la práctica (ver Sección 5B).

    c se calibra por cuadrados mínimos SIN ordenada al origen (regresión
    por el origen) de (P_medida - P_modelada) contra z = Po*(1 - Po/Pmax):
    ver Sección 4.
    
    Parameters
    ----------
    potencia_modelada : pd.Series
        Potencia modelada (Po) a corregir [kW].
    c : float, optional
        Parámetro de ajuste cuadrático (por defecto: -0.243434).
    pmax : float, optional
        Potencia máxima de referencia [kW] (por defecto: PMAX_KW).
    truncar_negativos : bool, optional
        Si True, se truncan los valores negativos a 0 (por defecto: True)."""
    x = potencia_modelada / pmax
    corregida = potencia_modelada * (1.0 + c * (1.0 - x))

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

    # Carga del registro de marcas de tiempo a descartar
    df_eliminados = pd.read_csv(ruta_eliminados, index_col=0)
    idx_eliminados = pd.to_datetime(df_eliminados.index)

    # =============================================================================
    # 2. CARGA Y HOMOGENIZACIÓN DE SERIES TEMPORALES
    # =============================================================================
    # --- GHI: promedio de los dos puntos de medición de la planta (CT1 y CT2) ---
    ghi_ct1_df = pd.read_csv(ruta_ghi_ct1, index_col=0)
    ghi_ct1_df.index = pd.to_datetime(ghi_ct1_df.index)
    nombre_col_ghi = ghi_ct1_df.columns[
        0]  # p. ej. "GHI(W/m2)": lo exige modelar_gti
    ghi_ct1 = ghi_ct1_df.iloc[:, 0]  # asegurar Serie 1D

    ghi_ct2_df = pd.read_csv(ruta_ghi_ct2, index_col=0)
    ghi_ct2_df.index = pd.to_datetime(ghi_ct2_df.index)
    ghi_ct2 = ghi_ct2_df.iloc[:, 0]  # asegurar Serie 1D

    idx_ghi_comun = ghi_ct1.index.intersection(ghi_ct2.index)
    ghi = (ghi_ct1.loc[idx_ghi_comun] + ghi_ct2.loc[idx_ghi_comun]) / 2.0
    # Se conserva el nombre de columna original (el que espera modelar_gti),
    # NO un nombre nuevo, porque planta_completa busca esa etiqueta puntual.
    ghi.name = nombre_col_ghi

    # --- Temperatura: promedio de los dos sensores (CT1 y CT2) ---
    df_temp = pd.read_csv(ruta_temp, index_col=0)
    df_temp.index = pd.to_datetime(df_temp.index)

    # CORRECCIÓN DE TEMPERATURA PROMEDIO
    temp1 = df_temp[
        f"{NOMBRE_PLANTA} - Meteo CT1 - METEO TEMPERATURA AMBIENTE (ºC)"]
    temp2 = df_temp[
        f"{NOMBRE_PLANTA} - Meteo CT2 - METEO TEMPERATURA AMBIENTE (ºC)"]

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

    # Homogenización de series temporales por intersección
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
    pot = df_pot[
        f"{NOMBRE_PLANTA} - Meter Satec PPC - POTENCIA ACTIVA EXPORTADA (kW)"]
    pot = pot.drop(index=idx_eliminados, errors='ignore')
    pot = pot.resample('10min', label='right', closed='right').mean()

    # =============================================================================
    # 3. EJECUCIÓN DEL MODELO Y SINCRONIZACIÓN
    # =============================================================================
    # Asegurar estructura de DataFrame para la entrada de irradiancia
    ghi_input = ghi.to_frame() if isinstance(ghi, pd.Series) else ghi

    # 1. Ejecución de la función modificada (retorna únicamente el DataFrame)
    df_res_planta = planta_completa(ghi_input, temp.squeeze())

    # 2. Extracción y conversión de la potencia neta simulada de W a kW
    pac = df_res_planta["P_Neta_W"] / 1000.0  # [kW]

    # 3. Asegurar dimensión 1D
    pot = pot.squeeze()
    pac = pac.squeeze()

    # 4. Intersección de índices
    idx_sincro = pot.index.intersection(pac.index)

    # 5. Alineación estricta y eliminación de registros incompletos
    df_sincro = pd.concat(
        {
            "pot": pot.loc[idx_sincro],
            "pac": pac.loc[idx_sincro]
        }, axis=1).dropna()

    pot_filtrada = df_sincro["pot"]
    pac_filtrada = df_sincro["pac"]
    idx_limpio = df_sincro.index

    # Re-alineación del perfil de irradiancia GTI
    gti = df_res_planta.loc[idx_limpio, "GTI_Wm2"]

    # =============================================================================
    # 3A. DETECCIÓN EMPÍRICA DE LOS TECHOS DE CAPACIDAD (MODELO Y MEDIDA)
    # =============================================================================
    # En vez de asumir un valor de capacidad (p. ej. 10000 kW) leído "a ojo"
    # de un gráfico o de la placa de los inversores, se toma el valor más
    # frecuente de cada serie: como el clipping es un tope duro (muchísimos
    # instantes truncados exactamente al mismo valor), ese valor es, por
    # lejos, la moda de la serie. Se hace por separado para el modelo
    # (capacidad AC de los inversores) y para la medida (límite de
    # exportación / conexión a red), porque no tienen por qué coincidir.

    def _detectar_techo(serie, nombre):
        conteo = serie.value_counts()
        techo = float(conteo.idxmax())
        n_en_techo = int(conteo.max())
        print(f"\n--- Techo detectado en {nombre} ---")
        print(f"Valor más frecuente: {techo:.6f} kW")
        print(f"Registros en ese valor exacto: {n_en_techo} de {len(serie)} "
              f"({100.0 * n_en_techo / len(serie):.3f} %)")
        print(f"Máximo de la serie: {serie.max():.6f} kW")
        if not math.isclose(techo, serie.max(), rel_tol=1e-9):
            print(
                "[ADVERTENCIA] El valor más frecuente no coincide con el máximo: "
                "revisar a mano (podría haber más de un nivel de clipping, o el "
                "máximo podría ser un outlier aislado en vez del techo real).")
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

    # Cálculo de métricas estadísticas de validación (modelo crudo, sin ajuste)
    metricas_planta = calcular_metricas(pot_filtrada, pac_filtrada)

    print("\n=======================================================")
    print("MÉTRICAS PLANTA: DATOS MEDIDOS VS MODELO (SIN AJUSTAR)")
    print("=======================================================")
    for k, v in metricas_planta.items():
        print(f"{k}: {v:.6f}")

    # =============================================================================
    # 3B. EXCLUSIÓN DE REGISTROS CON POTENCIA MEDIDA TOPEADA (SOLO CALIBRACIÓN)
    # =============================================================================
    # La potencia MEDIDA se topea en el límite de exportación de la planta
    # (capacidad AC / límite de conexión a red). En esos instantes la relación
    # modelo-medición no refleja sesgo de recurso solar sino recorte por
    # capacidad, así que se excluyen del conjunto usado para AJUSTAR (a, b).
    # No se excluyen del resto de los cálculos (métricas sin ajustar, PR,
    # pérdidas): la corrección después se aplica igual sobre toda la serie.
    TOLERANCIA_TOPE_KW = 0.0  # margen por debajo del tope que también se considera "topeado"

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
    # 4. AJUSTE CUADRÁTICO DE UN PARÁMETRO (SITE-ADAPTATION) CON VALIDACIÓN CRUZADA
    # =============================================================================
    # Pa = Po * (1 + c * (1 - Po/PMAX_KW)). Se calibra c por cuadrados mínimos
    # SIN ordenada al origen (regresión por el origen) de la diferencia
    # (P_medida - P_modelada) contra z = Po*(1 - Po/PMAX_KW):
    #   P_medida - P_modelada ~= c * z   =>   c = argmin sum((diff - c*z)^2)
    # IMPORTANTE: se calibra únicamente con pac_calibracion / pot_calibracion
    # (sin los registros topeados definidos en la Sección 3B).
    N_SPLITS = 5
    RANDOM_STATE = 42

    Po_calibracion = pac_calibracion.to_numpy()
    Pm_calibracion = pot_calibracion.to_numpy()
    z_calibracion = Po_calibracion * (1.0 - Po_calibracion / PMAX_KW)
    diff_calibracion = Pm_calibracion - Po_calibracion

    Z = z_calibracion.reshape(-1, 1)

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    parametros_folds = []
    rmse_folds = []
    mbe_folds = []

    print("\n=======================================================")
    print(f"VALIDACIÓN CRUZADA ({N_SPLITS} GRUPOS ALEATORIOS, SIN TOPEADOS)")
    print("=======================================================")

    for i, (idx_train, idx_test) in enumerate(kf.split(Z), start=1):
        Z_train, diff_train = Z[idx_train], diff_calibracion[idx_train]

        reg_fold = LinearRegression(fit_intercept=False)
        reg_fold.fit(Z_train, diff_train)
        c_i = float(reg_fold.coef_[0])

        Po_test = Po_calibracion[idx_test]
        Pm_test = Pm_calibracion[idx_test]
        Pa_test = Po_test * (1.0 + c_i * (1.0 - Po_test / PMAX_KW))

        rmse_i = float(np.sqrt(np.mean((Pa_test - Pm_test)**2)))
        mbe_i = float(np.mean(Pa_test - Pm_test))

        parametros_folds.append(c_i)
        rmse_folds.append(rmse_i)
        mbe_folds.append(mbe_i)

        print(
            f"Fold {i}: c = {c_i:.6f}  |  RMSE_test = {rmse_i:.3f} kW  MBE_test = {mbe_i:.3f} kW"
        )

    c_folds = np.array(parametros_folds)

    print(
        f"\nPromedio entre folds -> c = {c_folds.mean():.6f} (+/- {c_folds.std():.6f})"
    )
    print(f"RMSE_test promedio = {np.mean(rmse_folds):.3f} kW  |  "
          f"MBE_test promedio = {np.mean(mbe_folds):.3f} kW")

    # Parámetro final: ajuste sobre el conjunto completo de datos de
    # calibración (sin topeados). La validación cruzada de arriba sirve para
    # verificar que el ajuste es estable; el modelo final a usar en
    # producción se estima con todo el dato de calibración disponible.
    reg_final = LinearRegression(fit_intercept=False)
    reg_final.fit(Z, diff_calibracion)
    c_final = float(reg_final.coef_[0])

    print("\n=======================================================")
    print("PARÁMETRO FINAL DEL AJUSTE CUADRÁTICO (SITE-ADAPTATION)")
    print("=======================================================")
    print(f"c = {c_final:.6f}")
    print(f"Pmax usado = {PMAX_KW:.1f} kW (fijo, ver comentario en PMAX_KW)")
    print(f"Pa = Po * (1 + {c_final:.6f} * (1 - Po/{PMAX_KW:.1f}))")
    print(
        "\n[Recordatorio] Actualizá el default de c en aplicar_ajuste_cuadratico() "
        "con este nuevo valor.")

    # =============================================================================
    # 5. VERIFICACIÓN DE POTENCIAS NEGATIVAS Y APLICACIÓN DEL AJUSTE
    # =============================================================================
    # El ajuste (c de arriba) se aplica sobre TODA la serie sincronizada
    # (pac_filtrada), incluyendo los registros topeados que se excluyeron
    # solo de la calibración. pac_corregida_cruda es la curva SIN truncar en
    # 0 -> se usa solo para el diagnóstico de negativos de más abajo; no es
    # lo que se termina usando en el resto del script (eso es pac_corregida,
    # definida después con aplicar_ajuste_cuadratico y truncar_negativos=True
    # como salvaguarda, aunque no debería hacer falta -ver docstring-).
    pac_corregida_cruda = aplicar_ajuste_cuadratico(pac_filtrada,
                                                    c_final,
                                                    pmax=PMAX_KW,
                                                    truncar_negativos=False)

    n_negativas_antes = int((pac_filtrada < 0).sum())
    n_negativas_despues = int((pac_corregida_cruda < 0).sum())

    print("\n=======================================================")
    print("VERIFICACIÓN DE POTENCIAS NEGATIVAS")
    print("=======================================================")
    print(
        f"Registros con P modelada < 0 (antes del ajuste):   {n_negativas_antes}"
    )
    print(
        f"Registros con P corregida < 0 (después del ajuste): {n_negativas_despues}"
    )

    if n_negativas_despues > 0:
        print("Se truncan a 0 los valores negativos generados por el ajuste "
              "(no se esperaba ninguno para |c| < 1: revisar el valor de c).")
    else:
        print("Ninguno, como se esperaba por construcción de la fórmula "
              f"(c = {c_final:.6f}, |c| < 1).")

    # Sanity check de continuidad en el techo: cuánto vale la corrección justo
    # en el máximo de la serie modelada (debería quedar muy cerca de ese
    # mismo valor, sin el salto que había con el ajuste lineal + parche).
    po_max_obs = float(pac_filtrada.max())
    pa_en_max_obs = po_max_obs * (1.0 + c_final * (1.0 - po_max_obs / PMAX_KW))
    print(f"\nEn el máximo observado de P modelada ({po_max_obs:.3f} kW), "
          f"la corrección da Pa = {pa_en_max_obs:.3f} kW "
          f"(diferencia: {pa_en_max_obs - po_max_obs:+.3f} kW).")

    # =============================================================================
    # 5B. DIAGNÓSTICO DE LOS REGISTROS CON POTENCIA CORREGIDA NEGATIVA
    # =============================================================================
    n_total = len(pac_filtrada)
    idx_negativas = pac_corregida_cruda[pac_corregida_cruda < 0].index
    idx_resto = pac_corregida_cruda.index.difference(idx_negativas)

    fraccion_negativas = 100.0 * n_negativas_despues / n_total

    print("\n=======================================================")
    print("DIAGNÓSTICO: REGISTROS CON POTENCIA CORREGIDA NEGATIVA")
    print("=======================================================")
    print(
        f"Registros con corrección negativa: {n_negativas_despues} de {n_total} "
        f"({fraccion_negativas:.3f} % del total)")

    if n_negativas_despues > 0:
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

        UMBRAL_GTI = 100.0  # mismo umbral usado en el cálculo de PR (Sección 8)
        frac_negativas_bajo_umbral = 100.0 * (gti_negativas
                                              < UMBRAL_GTI).mean()
        frac_total_bajo_umbral = 100.0 * (gti < UMBRAL_GTI).mean()

        print(
            f"\n% de los registros negativos con GTI < {UMBRAL_GTI:.0f} W/m²: "
            f"{frac_negativas_bajo_umbral:.1f} %")
        print(
            f"% del total de registros con GTI < {UMBRAL_GTI:.0f} W/m²:      "
            f"{frac_total_bajo_umbral:.1f} %")
        if frac_negativas_bajo_umbral > frac_total_bajo_umbral:
            print(
                "-> Los registros negativos están sobrerrepresentados en baja "
                "irradiancia respecto del total. Con el ajuste cuadrático esto no "
                "debería pasar (Pa=0 exacto en Po=0 por construcción): si aparece, "
                "revisar el valor de c y de PMAX_KW.")

    # Chequeo de la hipótesis de autoconsumo nocturno: potencia MEDIDA negativa
    # contaminando el intercepto del ajuste.
    n_pot_negativa = int((pot_filtrada < 0).sum())
    print(
        f"\nRegistros con potencia MEDIDA negativa (posible autoconsumo nocturno): "
        f"{n_pot_negativa} de {n_total} ({100.0 * n_pot_negativa / n_total:.3f} %)"
    )
    if n_pot_negativa > 0:
        idx_pot_negativa = pot_filtrada[pot_filtrada < 0].index
        gti_pot_negativa = gti.loc[idx_pot_negativa]
        print(
            f"  GTI en esos registros -> media: {gti_pot_negativa.mean():.2f} W/m², "
            f"mediana: {gti_pot_negativa.median():.2f} W/m²")
        print(
            "  -> Si estos valores están cerca de GTI = 0, son candidatos a excluir "
            "del ajuste (autoconsumo nocturno, no es sesgo de recurso solar). Con "
            "el ajuste cuadrático esto pesa mucho menos que con el lineal, porque "
            "z=Po*(1-Po/Pmax) ya vale ~0 cerca de Po=0, pero conviene revisarlo igual."
        )

    pac_corregida = aplicar_ajuste_cuadratico(
        pac_filtrada,
        c_final,
        pmax=PMAX_KW,
        truncar_negativos=True,
    )

    # Métricas después del ajuste, para comparar contra las de la Sección 3
    metricas_planta_ajustada = calcular_metricas(pot_filtrada, pac_corregida)

    print("\n=======================================================")
    print("MÉTRICAS PLANTA: DATOS MEDIDOS VS MODELO (AJUSTADO)")
    print("=======================================================")
    for k, v in metricas_planta_ajustada.items():
        print(f"{k}: {v:.6f}")

    # =============================================================================
    # 6. VISUALIZACIÓN GRÁFICA: ANTES Y DESPUÉS DEL AJUSTE
    # =============================================================================
    # fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)

    x_data = pot_filtrada.to_numpy()
    y_antes = pac_filtrada.to_numpy()
    y_despues = pac_corregida.to_numpy()

    # axes[0].scatter(x_data, y_antes, s=4, color="darkblue", alpha=0.4)
    # axes[1].scatter(x_data, y_despues, s=4, color="darkgreen", alpha=0.4)

    val_min = min(x_data.min(), y_antes.min(), y_despues.min())
    val_max = max(x_data.max(), y_antes.max(), y_despues.max())

    # for ax, titulo in zip(axes, ["Antes del ajuste", "Después del ajuste"]):
    #     ax.plot(
    #         [val_min, val_max],
    #         [val_min, val_max],
    #         "r--",
    #         alpha=0.75,
    #         linewidth=1.5,
    #         label="Línea 1:1",
    #     )
    #     ax.set_xlabel("P medida [kW]")
    #     ax.set_title(titulo)
    #     ax.grid(True, linestyle=":", alpha=0.6)
    #     ax.legend(loc="upper left")

    # axes[0].set_ylabel("P modelo [kW]")
    # fig.suptitle("Diagrama de Dispersión: Potencia Medida vs. Modelo")
    # plt.tight_layout()
    # plt.show()

    plt.rcParams.update({
        'font.size': 13,
        'axes.labelsize': 15,
        'xtick.labelsize': 13,
        'ytick.labelsize': 13,
        'legend.fontsize': 13,
    })

    print(x_data, y_despues)
    plot_scatter_histograma(x_data,
                            y_despues,
                            xlabel="P medida (kW)",
                            ylabel="P modelo con ajuste cuadrático (kW)")
    plt.show()
    print('espero')
    raise SystemExit
    # Figuras por separado para poner en la tesis:
    print('Después del ajuste)')
    # plt.figure(figsize=(8, 6))
    # plt.scatter(x_data, y_despues, s=2, alpha=0.4, color='darkblue')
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
    # =============================================================================
    # 7. CÁLCULO EXTERNO DE PÉRDIDAS ENERGÉTICAS ACUMULADAS (BASE STC)
    # =============================================================================
    DT_HORAS = 5.0 / 60.0  # Paso de integración (5 min) [h]
    P_STC = 13346.28  # Potencia pico total instalada en STC [kW]
    G_STC = 1000.0  # Irradiancia STC de referencia [W/m²]

    # Extracción de pérdidas brutas en vatios (W) para los instantes válidos
    df_loss = df_res_planta.loc[idx_limpio]

    # 1. Energía Teórica Disponible en STC (Base de referencia 100%)
    e_stc_disp_kwh = (((df_loss["GTI_Wm2"] / G_STC) * P_STC) * DT_HORAS).sum()

    # 2. Integración de pérdidas energéticas por subsistema [kWh]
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
    # 8. CÁLCULO DEL PERFORMANCE RATIO (PR)
    # =============================================================================
    TIPO_VENTANA = "ano"
    PERIODO_EVALUAR = "2024"

    df_pr = pd.DataFrame(
        {
            "P_med": pot_filtrada,
            "P_mod": pac_filtrada,
            "P_mod_ajustada": pac_corregida,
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
        e_modelo_ajustado_kwh = (df_ventana["P_mod_ajustada"] * DT_HORAS).sum()
        irradiacion_kwh_m2 = ((df_ventana["GTI"] / G_STC) * DT_HORAS).sum()
        e_teorica_kwh = irradiacion_kwh_m2 * P_STC

        pr_medido = (e_medida_kwh / e_teorica_kwh) * 100.0
        pr_modelo_sin_ajustar = (e_modelo_kwh / e_teorica_kwh) * 100.0
        pr_modelo_ajustado = (e_modelo_ajustado_kwh / e_teorica_kwh) * 100.0

        error_pr_rel_sin_ajustar = (
            (pr_modelo_sin_ajustar - pr_medido) / pr_medido) * 100.0
        error_pr_rel_ajustado = (
            (pr_modelo_ajustado - pr_medido) / pr_medido) * 100.0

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
            f"Energía Modelo (ajustada):         {e_modelo_ajustado_kwh:.2f} kWh"
        )
        print(f"Energía Teórica Esperada (STC):    {e_teorica_kwh:.2f} kWh")
        print(f"PR Medido (Planta real):           {pr_medido:.2f} %")
        print(
            f"PR (sin ajustar):                  {pr_modelo_sin_ajustar:.2f} %"
        )
        print(f"PR (ajustado):                     {pr_modelo_ajustado:.2f} %")
        print(
            f"Error relativo de PR (sin ajustar): {error_pr_rel_sin_ajustar:.2f} %"
        )
        print(
            f"Error relativo de PR (ajustado):    {error_pr_rel_ajustado:.2f} %"
        )


if __name__ == "__main__":
    main()
