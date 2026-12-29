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

# cota = 'COTA DE TERRENO NATURAL'
cota = 'COTA TOPE DE HINCA'  # Descomenta esta línea para usar la cota de tope de hinca

# --- Datos del dataframe ---
x = df['COORDENADA X'].values - df['COORDENADA X'].values[0]
y = df['COORDENADA Y'].values - df['COORDENADA Y'].values[0]
z = df[cota].values

# --- Grilla de interpolación ---
res = 200
xi = np.linspace(x.min(), x.max(), res)
yi = np.linspace(y.min(), y.max(), res)
Xi, Yi = np.meshgrid(xi, yi)

# Interpolación (probá 'cubic', 'linear' o 'nearest' según tus datos)
Zi = griddata((x, y), z, (Xi, Yi), method='cubic')

# --- Plot ---
fig, ax = plt.subplots(figsize=(12, 12))

# Mapa de color
vmin, vmax = 52, 66  # ajustá vmin a tu mínimo

levels = np.linspace(vmin, vmax, 21)

cf = ax.contourf(Xi,
                 Yi,
                 Zi,
                 levels=levels,
                 cmap='terrain',
                 vmin=vmin,
                 vmax=vmax)
cbar = plt.colorbar(cf, ax=ax)
cbar.set_label(f'{cota} (m)', size=14)
cbar.ax.tick_params(labelsize=12)  # <--- Ajustá el número 14 a tu gusto

cs = ax.contour(Xi,
                Yi,
                Zi,
                levels=levels,
                colors='k',
                linewidths=0.3,
                alpha=0.5)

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

ax.set_xlabel('Coordenada X', fontsize=16)
ax.set_ylabel('Coordenada Y', fontsize=16)
# ax.set_title(f'Mapa de Nivel — {cota}')
ax.set_aspect('equal')
plt.tight_layout()
plt.show()
