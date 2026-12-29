import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas
from config import NOMBRE_PLANTA

import os

import pandas as pd
import numpy as np
from recurso_solar.utils.utils_general import concatenar_dfs, set_plot_style
import matplotlib.pyplot as plt

set_plot_style()

# Uso codigo
plot = False
save = False

# Corrijo corrimiento datos, esto se determino visualmente
fecha_lim = '2023-12'
shift = 2

# Limite para filtrado
ktp_lim = 0.90

# Defino rutas y leo datos de GHI
carpeta_solar = rutas.DATOS_SOLARES_CRUDOS
ruta_gti = rutas.DATOS_PROCESADOS / 'GTI_procesada_v6.csv'
# Datos/Datos_procesados/GTI_procesada_v6.csv

archivos_todos = os.listdir(carpeta_solar)
# Antes decía "Informe semanal_202", lo que dejaba afuera los "Informe
# mensual" (hay dos, ver diagnostico_sobreestimacion_clipping.py). Con
# "Informe" alcanza para agarrar semanales y mensuales por igual, y "$" not
# in file sigue descartando los archivos de bloqueo de Office (~$...).
archivos = [
    file for file in archivos_todos if "Informe" in file and "$" not in file
]

# Leo archivos de GHI crudos
df = concatenar_dfs(carpeta_solar, archivos)
saco_cols = [
    col for col in df.columns if "TEMPERATURA" in col or "TEMPERARTURA" in col
]

df.drop(columns=saco_cols, inplace=True)
# No tengo muy claro porqué, pero a veces aparecen duplicados
df = df.drop_duplicates(subset="Fecha", keep="last")
df.set_index("Fecha", inplace=True)
df.index = pd.to_datetime(df.index)
df = df.sort_index()
# Aplico corrimiento a los datos anteriores a fecha_lim
mask = df.index < fecha_lim
df.loc[mask] = df.loc[mask].shift(shift)

pot = df[f'{NOMBRE_PLANTA} - Meter Satec PPC - POTENCIA ACTIVA EXPORTADA (kW)']

# ── Deteccion de valores "clavados" en niveles sospechosos (~1000 y ~2000 kW) ──
# ── Bandas sospechosas (~1000 y ~2000 kW clavados) ────────────────────────
MAX_REP = 3  # racha en banda de > MAX_REP para marcar (igual que antes, se sigue
# usando para la banda de ~1000 kW: ahí el problema SÍ es un valor
# trabado por muchas muestras seguidas, tipo sensor congelado)
MAX_GAP = 1  # huecos de <= MAX_GAP puntos dentro del bloque se absorben (ver nota)
col = f'{NOMBRE_PLANTA} - Meter Satec PPC - POTENCIA ACTIVA EXPORTADA (kW)'

# Para la banda de ~2000 kW se comprobó que el fenómeno es distinto: es
# curtailment de UTE, que en este dataset se ve como pinchazos cortos y
# aislados (rachas de largo 1-3, nunca más largas), no como una meseta
# sostenida. Exigir racha > MAX_REP=3 deja afuera el 100% de los puntos, y
# aun bajando a MAX_REP=2 se pierde la mayoría (los de racha 1 y 2).
#
# Pero identificar el curtailment por un VALOR fijo (~2000 kW) es en sí un
# supuesto frágil: solo agarra los casos en que UTE ordenó justo ~2000 kW,
# y deja pasar como si fuera producción normal cualquier curtailment a otro
# nivel (5000, 7000, 8500, 9000, 9500 kW... todos los que aparecen en los
# informes semanales/mensuales de PPC). Y en el otro sentido, al sacarle la
# exigencia de racha para poder agarrar los pinchazos cortos, también
# termina borrando producción real que cae en esa banda por casualidad
# (ej. un momento nublado a ~2000 kW) sin que haya ninguna restricción de
# UTE activa en ese instante.
#
# El dato que resuelve ambos problemas a la vez ya está en `df`, porque
# viene de los mismos archivos "Informe semanal/mensual" de los que sale
# `pot`: el setpoint de PPC. En vez de adivinar la causa por el valor de
# pot, se compara pot contra el setpoint vigente en cada punto: si la
# planta estaba exportando al tope de lo que UTE le permitía EN ESE
# MOMENTO, es curtailment, sea cual sea el nivel de kW.
MAX_REP_2000_ACTUAL = MAX_REP  # método viejo (banda, con racha), se deja calculado solo para comparar
MAX_REP_2000_NUEVO = 0  # método intermedio (banda, sin racha), también solo para comparar


def mascara_banda(serie, low, high, max_rep):
    en_banda = serie.between(low, high)
    grupo = en_banda.ne(en_banda.shift()).cumsum()
    largo = en_banda.groupby(grupo).transform('size')
    return en_banda & (largo > max_rep)


def rellenar_bloques(mask, max_gap):
    """Rellena cada bloque de True desde su primer hasta su último punto,
    fusionando bloques separados por <= max_gap puntos."""
    out = pd.Series(False, index=mask.index)
    pos = np.flatnonzero(mask.to_numpy())
    if pos.size == 0:
        return out
    cortes = np.where(np.diff(pos) > max_gap +
                      1)[0] + 1  # corto donde el hueco es grande
    for bloque in np.split(pos, cortes):
        out.iloc[bloque[0]:bloque[-1] + 1] = True  # relleno de punta a punta
    return out


full_1000 = rellenar_bloques(mascara_banda(pot, 997, 1003, MAX_REP), MAX_GAP)

# ── Curtailment de UTE: identificado con el setpoint real, no con una banda ──
col_setpoint = f'{NOMBRE_PLANTA} - PPC - SET POINT ACTUAL POTENCIA ACTIVA (kW)'
setpoint = df[col_setpoint]

MARGEN_SETPOINT_KW = 100  # tolerancia por ruido/redondeo de la medición
TECHO_SIN_RESTRICCION_KW = 9900  # por debajo de esto el setpoint es una restricción
# real; revisar setpoint.value_counts() para confirmar
# cuál es el valor "normal" (sin curtailment) en la serie completa

hay_restriccion = setpoint < TECHO_SIN_RESTRICCION_KW
pot_topeada = pot >= (setpoint - MARGEN_SETPOINT_KW)
full_curtailment_setpoint = rellenar_bloques(hay_restriccion & pot_topeada,
                                             MAX_GAP)

# ── Comparación método de banda (viejo/intermedio) vs. método de setpoint ─────
full_2000_actual = rellenar_bloques(
    mascara_banda(pot, 1997, 2003, MAX_REP_2000_ACTUAL), MAX_GAP)
full_2000_nuevo = rellenar_bloques(
    mascara_banda(pot, 1997, 2003, MAX_REP_2000_NUEVO), MAX_GAP)

extra_setpoint = full_curtailment_setpoint & ~full_2000_nuevo
solo_banda = full_2000_nuevo & ~full_curtailment_setpoint

print("\n=======================================================")
print("COMPARACIÓN: BANDA ~2000 kW (VIEJO/INTERMEDIO) VS. SETPOINT (NUEVO)")
print("=======================================================")
print(
    f"Banda, con racha       (racha > {MAX_REP_2000_ACTUAL}):  {int(full_2000_actual.sum())} puntos"
)
print(
    f"Banda, sin racha       (cualquier racha):    {int(full_2000_nuevo.sum())} puntos"
)
print(
    f"Setpoint (cualquier nivel de kW):            {int(full_curtailment_setpoint.sum())} puntos"
)
print(
    f"\nPuntos que agarra el setpoint y la banda NO agarraba (curtailment a otro "
    f"nivel de kW, ej. 5000/7000/8500/9500): {int(extra_setpoint.sum())} "
    f"({100.0 * extra_setpoint.sum() / len(pot):.4f} % del total de la serie)")
print(
    f"Puntos que agarraba la banda y el setpoint dice que NO eran curtailment "
    f"(probable falso positivo, producción real que cayó en ~2000 kW por "
    f"casualidad): {int(solo_banda.sum())} "
    f"({100.0 * solo_banda.sum() / len(pot):.4f} % del total de la serie)")

if solo_banda.sum() > 0:
    print(
        "\nPrimeros 10 puntos que la banda marcaba mal (fecha, valor, setpoint vigente):"
    )
    print(
        pd.DataFrame({
            'pot': pot.loc[solo_banda],
            'setpoint': setpoint.loc[solo_banda],
        }).head(10))

# A partir de acá, el resto del script usa el método basado en SETPOINT.
full_2000 = full_curtailment_setpoint

pot_orig = pot.copy()
df.loc[full_1000 | full_2000, col] = np.nan  # escribo en df, no solo en pot
pot = df[col]

# ── Porcentaje de datos eliminados respecto al original ──────────────────
mask_menor_15 = pot < 15  # igual criterio que el registro de 'save'
mask_eliminados = full_1000 | full_2000 | mask_menor_15
n_orig = int(pot_orig.notna().sum())
n_elim = int((mask_eliminados & pot_orig.notna()).sum())
print("\n=======================================================")
print("DATOS ELIMINADOS RESPECTO AL ORIGINAL")
print("=======================================================")
print(f"Puntos originales (no NaN): {n_orig}")
print(f"~1000 kW (sensor trabado):  {int(full_1000.sum())} "
      f"({100.0 * full_1000.sum() / n_orig:.2f} %)")
print(f"Curtailment (setpoint):     {int(full_2000.sum())} "
      f"({100.0 * full_2000.sum() / n_orig:.2f} %)")
print(f"< 15 kW:                    {int(mask_menor_15.sum())} "
      f"({100.0 * mask_menor_15.sum() / n_orig:.2f} %)")
print(f"TOTAL eliminado:            {n_elim} ({100.0 * n_elim / n_orig:.2f} %)")

# print(f"\n~1000 kW (sensor trabado): {int(full_1000.sum())} puntos eliminados")
# print(
#     f"Curtailment de UTE (por setpoint): {int(full_2000.sum())} puntos eliminados"
# )
setpoint_cero = setpoint == 0
print(f"Puntos con setpoint=0: {int(setpoint_cero.sum())}")
print(
    f"...de los cuales de día (pot original > 15 kW en algún punto cercano): "
    f"{int((setpoint_cero & (pot_orig > 15)).sum())}")
print("\nFechas de los casos diurnos, si los hay:")
print(pot_orig.loc[setpoint_cero & (pot_orig > 15)])
# ── Registro de puntos eliminados por bandas ──────────────────────────────
if save:
    print('save')
    lt_15 = pot.loc[pot < 15].index
    motivo = pd.Series(index=pot_orig.index, dtype=object)
    motivo[full_1000] = '~1000'
    motivo[full_2000] = 'setpoint UTE'
    motivo[lt_15] = '<15'

    eliminados = pd.DataFrame({
        'valor_original': pot_orig[motivo.notna()],
        'motivo': motivo[motivo.notna()],
    })
    eliminados.index.name = 'Fecha'

    ruta_log = os.path.join(rutas.DATOS_PROCESADOS,
                            'eliminados_bandas_v3.csv')
    eliminados.to_csv(ruta_log)
    print(f"{len(eliminados)} puntos registrados en {ruta_log}")

if plot:
    plt.figure()
    plt.plot(pot_orig.index,
             pot_orig,
             color='lightgray',
             zorder=1,
             label='original')
    plt.plot(pot.index, pot, color='tab:blue', zorder=2, label='filtrado')
    plt.scatter(pot_orig.index[full_1000],
                pot_orig[full_1000],
                color='red',
                s=12,
                zorder=3,
                label='~1000 eliminado')
    plt.scatter(pot_orig.index[full_2000],
                pot_orig[full_2000],
                color='orange',
                s=12,
                zorder=3,
                label='setpoint UTE eliminado')
    plt.legend()
    plt.grid()
    plt.show()

df_gti = pd.read_csv(ruta_gti, index_col=0)
df_gti.index = pd.to_datetime(df_gti.index)
df_gti.drop(['CSZ'], axis=1, inplace=True)

gti = df_gti.mean(axis=1)
print(gti)

idx = gti.index.intersection(pot.index)

gti = gti.loc[idx]
pot = pot.loc[idx]

plt.figure()
plt.scatter(gti, pot, s=3, alpha=0.5)
plt.xlabel('GTI (W/m2)')
plt.ylabel('Potencia exportada')
plt.show()
