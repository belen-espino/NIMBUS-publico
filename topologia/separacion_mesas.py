import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

archivo = rutas.HINCAS
df = pd.read_excel(archivo, sheet_name='Hincas', skiprows=26)
df.drop(columns=['Unnamed: 0', 'Unnamed: 1'], inplace=True)
# Asumimos que la columna de mesa es la primera del df
col_mesa = df.columns[0]  # ajustá si tiene otro nombre
x = df['COORDENADA X'].values
y = df['COORDENADA Y'].values

ancho = x.max() - x.min()
largo = y.max() - y.min()

print(f"Ancho (X): {ancho:.2f} m")
print(f"Largo (Y): {largo:.2f} m")

z = df['COTA TOPE DE HINCA'].values

print(f"\nCota tope máxima: {z.max():.2f} m")
print(f"Cota tope mínima: {z.min():.2f} m")
print(f"Diferencia máxima de alturas: {z.max() - z.min():.2f} m")

# Separación en X entre mesas consecutivas
col_mesa = df.columns[0]
centros_x = df.groupby(col_mesa)['COORDENADA X'].mean().sort_values()
separaciones = centros_x.diff().dropna()

print(f"\nSeparación media en X: {separaciones.mean():.2f} m")
print(f"Separación min: {separaciones.min():.2f} m")
print(f"Separación max: {separaciones.max():.2f} m")

print(
    f'Pendiente máxima del tracker: {df["PENDIENTE DE TRACKER"].max() * 100:.2f} %'
)
print(
    f'Pendiente máxima del tracker en grados:{np.degrees(np.arctan(df["PENDIENTE DE TRACKER"].max())):.2f}°'
)
