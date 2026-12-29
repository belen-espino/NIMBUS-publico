import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # raíz del proyecto
import rutas

import pandas as pd

archivo = rutas.HINCAS
df = pd.read_excel(archivo, sheet_name='Hincas', skiprows=26)
df.drop(columns=['Unnamed: 0', 'Unnamed: 1'], inplace=True)

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

cota = 'Diferencia hinca y terreno'
# --- Datos del dataframe ---
x = df['COORDENADA X'].values
y = df['COORDENADA Y'].values
z = df['COTA TOPE DE HINCA'].values - df['COTA DE TERRENO NATURAL'].values

# --- Grilla de interpolación ---
res = 200
xi = np.linspace(x.min(), x.max(), res)
yi = np.linspace(y.min(), y.max(), res)
Xi, Yi = np.meshgrid(xi, yi)

# Interpolación (probá 'cubic', 'linear' o 'nearest' según tus datos)
Zi = griddata((x, y), z, (Xi, Yi), method='cubic')

# --- Plot ---
fig, ax = plt.subplots(figsize=(12, 8))

# Mapa de color

cf = ax.contourf(Xi, Yi, Zi, levels=20, cmap='terrain')
plt.colorbar(cf, ax=ax, label=f'{cota} (m)')

cs = ax.contour(Xi, Yi, Zi, levels=20, colors='k', linewidths=0.3, alpha=0.5)

# Líneas de contorno
cs = ax.contour(Xi, Yi, Zi, levels=20, colors='k', linewidths=0.3, alpha=0.5)
ax.clabel(cs, inline=True, fontsize=7, fmt='%.1f')

# Puntos reales
if cota == 'COTA TOPE DE HINCA':
    ax.scatter(x,
               y,
               c=z,
               cmap='terrain',
               edgecolors='k',
               s=20,
               linewidths=0.5,
               zorder=5)

ax.set_xlabel('Coordenada X')
ax.set_ylabel('Coordenada Y')
ax.set_title(f'Mapa de Nivel — {cota}')
ax.set_aspect('equal')
plt.tight_layout()
plt.show()
