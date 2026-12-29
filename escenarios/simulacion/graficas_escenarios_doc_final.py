import sys
from pathlib import Path

sys.path.insert(0,
                str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import os
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

# =============================================================================
# 1. CONFIGURACIÓN DE RUTAS DE ACCESO Y CARPETAS DE SALIDA
# =============================================================================
ruta_ghi = rutas.ESCENARIOS_SERIES / "escenario_3_2024-12-21.csv"
columnas = ["1-01", "2-13", "2-11"]

dir_resultados = rutas.carpeta(rutas.IMAGENES / "escenarios" / "simulaciones")

nombre_base = os.path.splitext(os.path.basename(ruta_ghi))[0]
ruta_grafico_salida = os.path.join(dir_resultados,
                                   f"grafico_{nombre_base}.png")

plt.rcParams.update({
    'font.size': 15,
    'axes.titlesize': 17,
    'axes.labelsize': 15,
    'legend.fontsize': 15
})

# =============================================================================
# 2. CARGA DE LA GHI DE LOS INVERSORES SELECCIONADOS
# =============================================================================
ghi = pd.read_csv(ruta_ghi, index_col=0)
ghi.index = pd.to_datetime(ghi.index)
ghi = ghi[columnas]

# =============================================================================
# 3. VISUALIZACIÓN GRÁFICA Y GUARDADO DE FIGURA
# =============================================================================
fig, ax = plt.subplots(figsize=(12, 6))

for col in columnas:
    ax.plot(ghi.index, ghi[col], label=f"Inversor {col}")

ax.set_xlabel("Hora")
ax.set_ylabel("GHI ($W/m^2$)")
ax.set_ylim(-50, 1450)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax.grid(True)
ax.legend(loc="upper right")

plt.tight_layout()
# plt.savefig(ruta_grafico_salida, dpi=300)
print(f"[INFO] Gráfico guardado en: {ruta_grafico_salida}")
plt.show()
