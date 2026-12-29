"""
Completa las series de GHI medidas en planta (CT1 y CT2) rellenando los
huecos con la serie satelital LCIM, llevándolas a la resolución 10-minutal
de LCIM, con un paso intermedio de site adaptation (lineal) del LCIM contra
cada CT.

Convención de etiquetas temporales de los datos de ENTRADA (son distintas
entre fuentes):

  - Medidas (CT1 / CT2), 5 minutales: la etiqueta está al FINAL del intervalo.
        etiqueta 10:05:00 -> representa el intervalo [10:00:00, 10:05:00)

  - Satelital (LCIM), 10 minutal: la etiqueta está CENTRADA en el intervalo.
        etiqueta 10:05:00 -> representa el intervalo [10:00:00, 10:10:00)

  El intervalo satelital de 10 minutos con etiqueta centrada L
  ([L-5min, L+5min)) coincide exactamente con dos intervalos de medida
  consecutivos de 5 minutos: el que termina en L (o sea [L-5min, L)) y el
  que termina en L+5min (o sea [L, L+5min)). Esos son "los dos valores
  necesarios" para reconstruir el promedio medido de ese slot de 10 minutos,
  y L+5min es la etiqueta de FIN del slot combinado de 10 minutos, en la
  misma convención que usan las medidas.

  La serie de SALIDA de este script queda en resolución 10-minutal con
  etiqueta al FINAL del intervalo (igual que las medidas), es decir en
  L + 5min.

Paso 1 - Site adaptation lineal de LCIM contra cada CT
-------------------------------------------------------
Para cada CT se sincroniza, a nivel 10-minutal, el promedio de las dos
medidas de 5 min (solo en los slots donde ambas están presentes) contra el
valor LCIM en la etiqueta centrada L correspondiente. Sobre ese conjunto
sincronizado se ajusta una corrección lineal de dos parámetros:

    LCIM_corregido = a * LCIM + b

Los parámetros (a, b) se estiman por cuadrados mínimos. Se usa validación
cruzada de 5 folds (K=5) para verificar la estabilidad del ajuste (se
imprime a y b de cada fold, y su media +/- desvío), y el ajuste final que
efectivamente se usa para corregir LCIM se calibra sobre la totalidad del
conjunto de datos sincronizado de ese CT (un ajuste distinto para CT1 y
para CT2).

La calibración (los folds, el ajuste final y las métricas antes/después) se
hace SOLO sobre los slots de 10 min completamente diurnos, es decir donde el
coseno del ángulo cenital (columna CSZ de los archivos de medida) es >= 0 en
las dos medidas de 5 min que lo componen. Esto evita que los métricas
relativas (rMBD, rRMSD) queden distorsionadas por la enorme cantidad de
slots nocturnos con GHI y error ~0 (rMBD se diluye igual que el denominador
y no cambia, pero rRMSD sí, porque el numerador -RMS- se diluye más lento
que el denominador -lineal-, así que incluir la noche infla el rRMSD sin que
el ajuste sea en realidad peor).

Se imprimen las métricas de error (MBD, RMSD, sigma, rMBD, rRMSD, rSigma),
calculadas con recurso_solar.utils.utils_general.calcular_metricas, de LCIM
vs GHI medido, antes y después de aplicar el site adaptation.

Paso 2 - Completado de la serie a 10 minutos
---------------------------------------------
El (a, b) calibrado con datos diurnos se aplica igual a TODO el LCIM (día y
noche): de noche LCIM ya vale ~0, así que el término "b" lo puede llevar
levemente negativo, y por eso el LCIM corregido se recorta en 0 (un GHI
negativo no tiene sentido físico). Este recorte es casi siempre intrascendente
de noche/en crepúsculo y no afecta los valores de día, donde LCIM_corregido
da valores positivos consistentes con lo calibrado.

Para cada slot de 10 minutos (etiqueta de fin L+5min), de día o de noche:
  - Si están las DOS medidas de 5 min que lo componen: el valor final es el
    promedio de ambas, origen = "medido".
  - Si falta alguna de las dos (o las dos): el valor final es el LCIM
    CORREGIDO y recortado en 0 (con el (a, b) de ese CT) en L, origen =
    "satelital_ajustado".
  - Si tampoco hay dato satelital en L: queda vacío, origen = "sin_dato".

La cobertura (medido / satelital / sin_dato) se calcula sobre TODOS los
slots, de día y de noche, porque de noche no filtrar no distorsiona nada (el
valor esperado es ~0 caiga del lado que caiga).

Uso:
    python completar_ghi_satelital.py

Genera:
    Datos/Datos_procesados/GHI_filtrada_completada_CT1.csv
    Datos/Datos_procesados/GHI_filtrada_completada_CT2.csv

cada uno con columnas: Fecha, GHI(W/m2), origen
"""
import sys
from pathlib import Path

sys.path.insert(0,
                str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt

from recurso_solar.utils.utils_general import calcular_metricas, plot_scatter_histograma
from recurso_solar.utils.programas_Agustin.FunPy.ver_datos_graficas import graficar_datos_estacion
from config import location, LIM_COSZ
from pvlib import solarposition

# ---------------------------------------------------------------------------
# Rutas de entrada / salida
# ---------------------------------------------------------------------------
ruta_ghi_1 = rutas.DATOS_PROCESADOS / "GHI_CT1_etiqueta_al_final_v10.csv"  # 5-minutal
ruta_ghi_2 = rutas.DATOS_PROCESADOS / "GHI_CT2_etiqueta_al_final_v10.csv"  # 5-minutal
ruta_lcim = rutas.LCIM  # 10-minutal

carpeta_salida = rutas.DATOS_PROCESADOS
carpeta_figuras = rutas.carpeta(rutas.IMAGENES / 'recurso_solar' / 'ghi')
salida_ct1 = os.path.join(carpeta_salida, 'GHI_filtrada_completada_CT1.csv')
salida_ct2 = os.path.join(carpeta_salida, 'GHI_filtrada_completada_CT2.csv')

COL_MEDIDO = 'GHI(W/m2)'
COL_CSZ = 'CSZ'
COL_SATELITAL = 'GHI'
K_FOLDS = 5
RANDOM_STATE = 0


def calcular_cosz(indice, location):
    """Calcula el coseno del ángulo cenital solar (a partir del zenith
    verdadero de pvlib) para cada timestamp de `indice`, usando la posición
    geográfica de `location`. Si `indice` es naive (sin tz), se asume que
    ya está en hora local de `location['tz']` y se localiza antes de
    pasarlo a pvlib (pvlib necesita timestamps tz-aware para ubicar
    correctamente el sol en el tiempo)."""
    if indice.tz is None:
        indice_tz = indice.tz_localize(location['tz'])
    else:
        indice_tz = indice.tz_convert(location['tz'])

    solpos = solarposition.get_solarposition(
        indice_tz,
        latitude=location['latitude'],
        longitude=location['longitude'],
        altitude=location.get('altitude', 0),
    )
    return np.cos(np.radians(solpos['zenith'].to_numpy()))


# ---------------------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------------------
def cargar_medido(ruta):
    """Lee un CSV de GHI medido (Fecha, GHI(W/m2), CSZ) con etiqueta al
    final del intervalo de 5 min. CSZ es el coseno del ángulo cenital,
    usado más adelante para restringir el site adaptation a slots diurnos.
    Devuelve un DataFrame indexado por Fecha, ordenado y sin duplicados de
    índice (se conserva el último valor en caso de duplicado)."""
    df = pd.read_csv(ruta, parse_dates=['Fecha'])
    df = df.dropna(subset=['Fecha']).sort_values('Fecha')
    n_dup = df['Fecha'].duplicated().sum()
    if n_dup:
        print(
            f'  [!] {ruta}: {n_dup} timestamps duplicados, se conserva el último'
        )
        df = df.drop_duplicates(subset='Fecha', keep='last')
    df = df.set_index('Fecha')[[COL_MEDIDO, COL_CSZ]]
    df.index.name = 'Fecha'
    return df


def cargar_satelital(ruta):
    """Lee el CSV satelital LCIM (datetime, GHI) con etiqueta centrada en el
    intervalo de 10 minutos. Devuelve una Serie indexada por datetime."""
    df = pd.read_csv(ruta, parse_dates=['datetime'])
    df = df.dropna(subset=['datetime']).sort_values('datetime')
    n_dup = df['datetime'].duplicated().sum()
    if n_dup:
        print(
            f'  [!] {ruta}: {n_dup} timestamps duplicados, se conserva el último'
        )
        df = df.drop_duplicates(subset='datetime', keep='last')
    serie = df.set_index('datetime')[COL_SATELITAL]
    serie.index.name = 'datetime'
    return serie


# ---------------------------------------------------------------------------
# Grilla 10-minutal (etiqueta centrada L, igual que LCIM) compartida entre
# el site adaptation y el completado final
# ---------------------------------------------------------------------------
def fase_10min(indice_lcim):
    """Determina el minuto de fase de la grilla LCIM (p.ej. 5, para
    etiquetas en :05, :15, :25, ...) a partir del valor más frecuente,
    para ser robustos a algún timestamp corrido u ocasional."""
    return int(pd.Series(indice_lcim.minute % 10).mode().iloc[0])


def construir_grilla_10min(medido, lcim):
    """Arma, en la grilla 10-minutal con etiqueta centrada L (fase de
    LCIM), las series alineadas por índice:
      - promedio_medido: promedio de las 2 medidas de 5 min (L y L+5min)
        cuando ambas están presentes; NaN si falta alguna.
      - lcim_en_L: valor LCIM en L (NaN si no hay).
      - ambos_presentes: bool, True si están las dos medidas de 5 min.
      - diurno: bool, True si el slot es completamente diurno (CSZ >= 0
        en L y en L+5min). Si CSZ no está disponible en alguno de los dos
        (p.ej. por un hueco crudo en la medida), queda en False: para
        calibrar el site adaptation solo interesan los slots que
        confirmadamente son de día.
    """
    grilla_5min = pd.date_range(medido.index.min(),
                                medido.index.max(),
                                freq='5min')
    ghi_completo = medido[COL_MEDIDO].reindex(grilla_5min)
    csz_completo = medido[COL_CSZ].reindex(grilla_5min)

    fase = fase_10min(lcim.index)
    labels_10min = grilla_5min[grilla_5min.minute % 10 == fase]
    offset_5min = labels_10min + pd.Timedelta(minutes=5)

    val_L = ghi_completo.reindex(labels_10min).to_numpy()
    val_L_mas_5 = ghi_completo.reindex(offset_5min).to_numpy()
    ambos_presentes = ~np.isnan(val_L) & ~np.isnan(val_L_mas_5)
    promedio_medido = np.where(ambos_presentes, (val_L + val_L_mas_5) / 2,
                               np.nan)

    csz_L = csz_completo.reindex(labels_10min).to_numpy()
    csz_L_mas_5 = csz_completo.reindex(offset_5min).to_numpy()
    # np.nan >= 0 da False, así que un CSZ faltante excluye el slot del
    # subconjunto diurno en vez de colarse por error.
    diurno = (csz_L >= 0) & (csz_L_mas_5 >= 0)

    lcim_en_L = lcim.reindex(labels_10min).to_numpy()

    return pd.DataFrame(
        {
            'promedio_medido': promedio_medido,
            'lcim_en_L': lcim_en_L,
            'ambos_presentes': ambos_presentes,
            'diurno': diurno,
        },
        index=labels_10min)


# ---------------------------------------------------------------------------
# Paso 1: site adaptation lineal de LCIM contra cada CT
# ---------------------------------------------------------------------------
def site_adaptation_lineal(grilla_10min,
                           nombre_ct,
                           k=K_FOLDS,
                           random_state=RANDOM_STATE):
    """Ajusta LCIM_corregido = a*LCIM + b contra el promedio medido de cada
    CT, usando el subconjunto sincronizado y DIURNO (2 medidas de 5 min
    presentes, LCIM disponible y CSZ >= 0 en todo el slot). Imprime (a, b)
    por fold de una CV de k folds (chequeo de estabilidad) y el ajuste
    final calibrado sobre todos los puntos sincronizados. Devuelve
    (a_final, b_final)."""
    sincronizado = grilla_10min[grilla_10min['ambos_presentes']
                                & grilla_10min['lcim_en_L'].notna()
                                & grilla_10min['diurno']]
    x = sincronizado['lcim_en_L'].to_numpy()
    y = sincronizado['promedio_medido'].to_numpy()
    n = len(x)

    print(
        f'--- Site adaptation lineal: LCIM -> {nombre_ct} '
        f'(n={n} puntos 10-minutales sincronizados y diurnos, {k}-fold CV) ---'
    )

    kf = KFold(n_splits=k, shuffle=True, random_state=random_state)
    a_folds, b_folds = [], []
    for i, (idx_train, _idx_test) in enumerate(kf.split(x), start=1):
        a_i, b_i = np.polyfit(x[idx_train], y[idx_train], 1)
        a_folds.append(a_i)
        b_folds.append(b_i)
        print(f'  fold {i}: a = {a_i:.4f}, b = {b_i:.4f}')
    a_folds = np.array(a_folds)
    b_folds = np.array(b_folds)
    print(f'  media +/- std entre folds: '
          f'a = {a_folds.mean():.4f} +/- {a_folds.std():.4f}, '
          f'b = {b_folds.mean():.4f} +/- {b_folds.std():.4f}')

    a_final, b_final = np.polyfit(x, y, 1)
    print(f'  ajuste final (calibrado con todos los puntos sincronizados): '
          f'a = {a_final:.4f}, b = {b_final:.4f}')

    medida = pd.Series(y)
    estimativo_antes = pd.Series(x)
    estimativo_despues = a_final * estimativo_antes + b_final

    metricas_antes = calcular_metricas(medida=medida,
                                       estimativo=estimativo_antes)
    metricas_despues = calcular_metricas(medida=medida,
                                         estimativo=estimativo_despues)

    print(
        f'\n  Error LCIM vs GHI medido ({nombre_ct}) - ANTES del site adaptation:'
    )
    print(metricas_antes.to_string())
    print(
        f'\n  Error LCIM vs GHI medido ({nombre_ct}) - DESPUÉS del site adaptation:'
    )
    print(metricas_despues.to_string())
    print()

    return a_final, b_final


# ---------------------------------------------------------------------------
# Paso 2: completado a nivel 10-minutal, etiqueta al final del intervalo
# ---------------------------------------------------------------------------
def completar_serie_10min(grilla_10min, lcim_corregido_en_L, nombre_serie=''):
    """... (docstring igual, agregando: el resultado se corrige según el
    cosz solar calculado con pvlib en la etiqueta de fin de intervalo:
      - cosz < 0 (de noche): el valor final se fuerza a 0.
      - 0 <= cosz < LIM_COSZ (crepúsculo): el valor final se pasa a NaN.
      - cosz >= LIM_COSZ: el valor final queda sin cambios.
    """
    lcim_corregido_en_L = np.clip(lcim_corregido_en_L, 0, None)

    valor_final = grilla_10min['promedio_medido'].to_numpy().copy()
    origen = np.where(grilla_10min['ambos_presentes'], 'medido',
                      'sin_dato').astype(object)

    huecos = np.isnan(valor_final)
    rellenables = huecos & ~np.isnan(lcim_corregido_en_L)
    valor_final[rellenables] = lcim_corregido_en_L[rellenables]
    origen[rellenables] = 'satelital_ajustado'

    etiqueta_fin = grilla_10min.index + pd.Timedelta(minutes=5)
    resultado = pd.DataFrame({
        COL_MEDIDO: valor_final,
        'origen': origen,
    },
                             index=etiqueta_fin)
    resultado.index.name = 'Fecha'

    # --- Corrección por cosz (pvlib) ---
    cosz = calcular_cosz(resultado.index, location)
    de_noche = cosz < 0
    crepusculo = (cosz >= 0) & (cosz < LIM_COSZ)

    resultado.loc[de_noche, COL_MEDIDO] = 0
    resultado.loc[de_noche, 'origen'] = 'noche'

    resultado.loc[crepusculo, COL_MEDIDO] = np.nan
    resultado.loc[crepusculo, 'origen'] = 'sin_dato'
    # ------------------------------------

    total = len(resultado)
    n_medido = int((resultado['origen'] == 'medido').sum())
    n_satelital = int((resultado['origen'] == 'satelital_ajustado').sum())
    n_noche = int(de_noche.sum())
    n_crepusculo = int(crepusculo.sum())
    n_sin_dato = int((resultado['origen'] == 'sin_dato').sum())
    print(
        f'  {nombre_serie} ({location["name"]}): {total} slots de 10 min | '
        f'medidos (promedio 2x5min) {n_medido} ({n_medido/total:.1%}) | '
        f'rellenados con satélite ajustado {n_satelital} ({n_satelital/total:.1%}) | '
        f'forzados a 0 por cosz<0 (noche) {n_noche} ({n_noche/total:.1%}) | '
        f'descartados por 0<=cosz<{LIM_COSZ} (crepúsculo) {n_crepusculo} '
        f'({n_crepusculo/total:.1%}) | '
        f'sin dato (total) {n_sin_dato} ({n_sin_dato/total:.1%})')

    return resultado


COLOR_SERIE_MEDIDO = '#0F2A44'
COLOR_SERIE_LCIM = '#F28C28'


def graficar_serie_completada(completo, nombre_serie, ruta_figura):
    """Serie temporal de la serie final, con color según el origen del dato:
    medido (#0F2A44) o LCIM ajustado (#F28C28). Los slots nocturnos
    (forzados a 0) y sin dato no se dibujan."""
    completo = completo.loc['2023-08-12':'2023-08-14']
    fig, ax = plt.subplots(figsize=(14, 4.5))
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    for origen, color, etiqueta in [
        ('medido', COLOR_SERIE_MEDIDO, 'Medido'),
        ('satelital_ajustado', COLOR_SERIE_LCIM, 'LCIM'),
    ]:
        sub = completo[completo['origen'] == origen]
        ax.scatter(sub.index,
                   sub[COL_MEDIDO],
                   s=20,
                   color=color,
                   label=etiqueta,
                   linewidths=0)
    ax.set_xlabel('Fecha')
    ax.set_ylabel(r'GHI (W/m$^2$)')
    ax.legend(markerscale=1, loc='lower right')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta_figura, dpi=300, transparent=True)
    print(f'  -> figura guardada en {ruta_figura}')
    plt.show()


def procesar(ruta_medido, ruta_salida, lcim, nombre_serie):
    print(f'=== Procesando {nombre_serie} ({ruta_medido}) ===')
    medido = cargar_medido(ruta_medido)
    grilla_10min = construir_grilla_10min(medido, lcim)

    a_final, b_final = site_adaptation_lineal(grilla_10min, nombre_serie)
    graficar_dispersion_ghi_lcim(
        grilla_10min,
        a_final,
        b_final,
        nombre_serie,
        os.path.join(carpeta_figuras,
                     f'dispersion_GHI_LCIM_{nombre_serie}.png'),
    )
    lcim_corregido_en_L = a_final * grilla_10min['lcim_en_L'].to_numpy(
    ) + b_final

    completo = completar_serie_10min(grilla_10min,
                                     lcim_corregido_en_L,
                                     nombre_serie=nombre_serie)
    graficar_datos_estacion(completo[COL_MEDIDO], completo.index, 10,
                            nombre_serie, -3, f'GHI completada {nombre_serie}',
                            1200)
    plt.show()

    graficar_serie_completada(
        completo, nombre_serie,
        rutas.carpeta(rutas.IMAGENES / 'recurso_solar/ghi') /
        f'serie_temporal_GHI_completada_{nombre_serie}.png')

    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)
    completo.to_csv(ruta_salida)
    print(f'  -> guardado en {ruta_salida}\n')
    return completo


# ---------------------------------------------------------------------------
# Paso 3: Grafica
# ---------------------------------------------------------------------------
COLOR_DATOS = '#2a78d6'  # puntos
COLOR_11 = "#FF0000"  # línea 1:1 de referencia


def graficar_dispersion_ghi_lcim(grilla_10min, a_final, b_final, nombre_ct,
                                 ruta_figura):
    """Diagrama de dispersión (hexbin) GHI medido (eje x) vs. GHI LCIM
    (eje y), antes y después del site adaptation, para el subconjunto
    sincronizado y diurno (el mismo que se usó para calibrar). Guarda dos
    figuras: <ruta_figura>_antes.<ext> y <ruta_figura>_despues.<ext>."""
    sincronizado = grilla_10min[grilla_10min['ambos_presentes']
                                & grilla_10min['lcim_en_L'].notna()
                                & grilla_10min['diurno']]
    ghi_medido = sincronizado['promedio_medido'].to_numpy()
    ghi_lcim = sincronizado['lcim_en_L'].to_numpy()
    ghi_lcim_corregido = a_final * ghi_lcim + b_final

    base, ext = os.path.splitext(ruta_figura)

    for ghi_lcim_i, sufijo in [(ghi_lcim, 'antes'),
                               (ghi_lcim_corregido, 'despues')]:
        print(sufijo)
        plot_scatter_histograma(
            ghi_medido,
            ghi_lcim_i,
            xlabel=r'GHI medido (W/m$^2$)',
            ylabel=r'GHI$_{LCIM}$ (W/m$^2$)',
        )
        plt.show()


def main():
    print('Cargando serie satelital LCIM...')
    lcim = cargar_satelital(ruta_lcim)
    print(f'  LCIM: {len(lcim)} registros 10-minutales\n')

    procesar(ruta_ghi_1, salida_ct1, lcim, 'CT1')
    procesar(ruta_ghi_2, salida_ct2, lcim, 'CT2')


if __name__ == '__main__':
    main()
