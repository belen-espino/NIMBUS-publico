"""
Analiza la geometría del terreno y la orientación de las filas de mesas a partir
de datos topográficos contenidos en una planilla Excel.

El script realiza dos cálculos principales:

1. Ajuste de plano del terreno:
   - Utiliza las coordenadas X, Y y la cota de terreno natural (Z) para ajustar
     un plano del tipo z = a*x + b*y + c mediante mínimos cuadrados.
   - A partir de ese plano calcula:
       * Pendiente media del terreno (slope) en grados.
       * Azimut de máxima pendiente (slope azimuth), definido como:
         0° = Norte, 90° = Este, 180° = Sur, 270° = Oeste.
       * Gradientes dz/dx y dz/dy.

2. Orientación de filas (axis azimuth):
   - Agrupa los datos por mesa/fila.
   - Para cada grupo calcula el azimut entre el primer y último punto.
   - Obtiene el promedio de todos los azimuts para estimar la orientación
     general de las filas del parque.

Entrada:
    Archivo Excel con hoja 'Hincas' y columnas:
    - COORDENADA X
    - COORDENADA Y
    - COTA DE TERRENO NATURAL
    - Columna identificadora de mesa/fila

Salida:
    Impresión en consola de:
    - Pendiente del terreno
    - Azimut de pendiente
    - Coeficientes del plano ajustado
    - Azimut medio de las filas
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas

import numpy as np
import pandas as pd

archivo = rutas.HINCAS
df = pd.read_excel(archivo, sheet_name='Hincas', skiprows=26)
df.drop(columns=['Unnamed: 0', 'Unnamed: 1'], inplace=True)
# Asumimos que la columna de mesa es la primera del df
col_mesa = df.columns[0]

# # Para plano local
# # Definir zona de análisis
# x_min = 422380
# x_max = 422420
# y_min = 6524400
# y_max = 6524525

# # Filtrar puntos dentro del rectángulo
# df = df[(df['COORDENADA X'] >= x_min) & (df['COORDENADA X'] <= x_max) &
#         (df['COORDENADA Y'] >= y_min) & (df['COORDENADA Y'] <= y_max)].copy()

# Slope azimuth
x = df['COORDENADA X'].values
y = df['COORDENADA Y'].values
z = df['COTA DE TERRENO NATURAL'].values

# Ajustar plano z = a*x + b*y + c
A = np.column_stack([x, y, np.ones_like(x)])
(a, b, c), _, _, _ = np.linalg.lstsq(A, z, rcond=None)

# Pendiente y azimut del terreno
slope_rad = np.arctan(np.sqrt(a**2 + b**2))
slope_deg = np.degrees(slope_rad)

# Azimut: dirección de máxima pendiente (0=Norte, 90=Este, 180=Sur, 270=Oeste)
slope_azimuth = np.degrees(np.arctan2(a, b)) % 360

print(f"Pendiente del terreno: {slope_deg:.3f}°")
print(f"Slope azimuth: {slope_azimuth:.1f}°")
print(f"Coeficientes del plano: dz/dx={a:.6f}, dz/dy={b:.6f}")
# Axis azimuth
col_mesa = df.columns[0]
azimuths = []

for mesa, grupo in df.groupby(col_mesa):
    xm = grupo['COORDENADA X'].values
    ym = grupo['COORDENADA Y'].values
    if len(xm) < 2:
        continue
    dx = xm[-1] - xm[0]
    dy = ym[-1] - ym[0]
    az = np.degrees(np.arctan2(dx, dy)) % 360
    azimuths.append(az)

axis_azimuth = np.mean(azimuths)
print(f"\nAxis azimuth (orientación de filas): {axis_azimuth:.1f}°")
