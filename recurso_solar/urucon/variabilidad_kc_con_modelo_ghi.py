import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

RUTA_MEAS = rutas.DATOS_PROCESADOS
matriz_kc = pd.read_csv(RUTA_MEAS / 'matriz_kc_modelo_ghi.csv', index_col=0)
matriz_kc.index = pd.to_datetime(matriz_kc.index)
plot = True

# Clasificar columnas por cantidad de GTI promediadas
cols_x1 = [
    c for c in matriz_kc.columns
    if (c.startswith('KC_CT') and ("NORTE" in c or "SUR" in c))
]  # 4 originales
cols_x2 = [
    c for c in matriz_kc.columns
    if c.startswith('KC_AVG') and c.count('CT') == 2
]
cols_x3 = [
    c for c in matriz_kc.columns
    if c.startswith('KC_AVG') and c.count('CT') == 3
]
cols_x4 = ['KC_AVG_TOTAL']  # es una sola columna
col_ct1 = 'KC_CT1'
col_ct2 = 'KC_CT2'
col_mean = 'AVG_MODELO'


# Calcular std para cada columna
def stds(cols):
    return [matriz_kc[c].std() for c in cols]


std_x1 = stds(cols_x1)
std_x2 = stds(cols_x2)
std_x3 = stds(cols_x3)
std_x4 = stds(cols_x4)
std_ct1 = matriz_kc[col_ct1].std()
std_ct2 = matriz_kc[col_ct2].std()
std_mean = matriz_kc[col_mean].std()

print(std_x1, std_x2, std_x3, std_x4, std_ct1, std_ct2, std_mean)

mean_x1 = np.mean(std_x1)
mean_x2 = np.mean(std_x2)
mean_x3 = np.mean(std_x3)
means = [mean_x1, mean_x2, mean_x3, std_x4[0]]
# Armar datos para el plot
x_vals = [1] * len(std_x1) + [2] * len(std_x2) + [3] * len(std_x3) + [4] * len(
    std_x4)
y_vals = std_x1 + std_x2 + std_x3 + std_x4

# Plot
width = 0.12
group_gap = 0.3


def calcular_offsets(n):
    total = n * width
    return np.linspace(-total / 2 + width / 2, total / 2 - width / 2, n)


offsets_x1 = calcular_offsets(len(std_x1))
offsets_x2 = calcular_offsets(len(std_x2))
offsets_x3 = calcular_offsets(len(std_x3))
offsets_x4 = calcular_offsets(len(std_x4))

pos = ([1 + o for o in offsets_x1] + [2 + o for o in offsets_x2] +
       [3 + o for o in offsets_x3] + [4 + o for o in offsets_x4])

if plot:
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(pos,
           y_vals,
           width=0.12,
           color='steelblue',
           alpha=0.7,
           edgecolor='black')
    ax.axhline(std_ct1,
               color='black',
               linestyle='--',
               linewidth=1.5,
               label=f'CT1 (σ={std_ct1:.4f})')
    ax.axhline(std_ct2,
               color='gray',
               linestyle='--',
               linewidth=1.5,
               label=f'CT2 (σ={std_ct2:.4f})')
    ax.axhline(std_mean,
               color='green',
               linestyle='--',
               linewidth=1.5,
               label=f'Modelo (σ={std_mean:.4f})')
    ax.plot([1, 2, 3, 4],
            means,
            color='red',
            linestyle='--',
            marker='o',
            linewidth=1.5,
            label='Media por grupo')

    ax.set_xlabel('Cantidad de GTI promediadas')
    ax.set_ylabel('Variabilidad (σ del Kc)')
    ax.set_title(
        'Variabilidad del Kc según cantidad de sensores promediados (Modelo GHI)'
    )
    ax.set_xticks([1, 2, 3, 4])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()

# Mean kc
mean_kc_x1 = [matriz_kc[c].mean() for c in cols_x1]

print(f"{'Sensor':<20}{'Mean Kc':>10}")
print("-" * 30)
for col, m in zip(cols_x1, mean_kc_x1):
    print(f"{col:<20}{m:>10.4f}")
print("-" * 30)
print(f"{'Promedio':<20}{np.mean(mean_kc_x1):>10.4f}")


def means_kc(cols):
    return [matriz_kc[c].mean() for c in cols]


mean_kc_x1 = means_kc(cols_x1)
mean_kc_x2 = means_kc(cols_x2)
mean_kc_x3 = means_kc(cols_x3)
mean_kc_x4 = means_kc(cols_x4)
mean_kc_ct1 = matriz_kc[col_ct1].mean()
mean_kc_ct2 = matriz_kc[col_ct2].mean()
mean_kc_mean = matriz_kc[col_mean].mean()

print(f"{'Grupo':<15}{'Mean Kc':>10}")
print("-" * 25)
print(f"{'x1 (1 GTI)':<15}{np.mean(mean_kc_x1):>10.4f}")
print(f"{'x2 (2 GTI)':<15}{np.mean(mean_kc_x2):>10.4f}")
print(f"{'x3 (3 GTI)':<15}{np.mean(mean_kc_x3):>10.4f}")
print(f"{'x4 (4 GTI)':<15}{mean_kc_x4[0]:>10.4f}")
print(f"{'CT1':<15}{mean_kc_ct1:>10.4f}")
print(f"{'CT2':<15}{mean_kc_ct2:>10.4f}")
print(f"{'Modelo':<15}{mean_kc_mean:>10.4f}")


# Coeficientes de variación
# Calcular coeficiente de variación para cada columna
def cvs(cols):
    return [matriz_kc[c].std() / matriz_kc[c].mean() for c in cols]


cv_x1 = cvs(cols_x1)
cv_x2 = cvs(cols_x2)
cv_x3 = cvs(cols_x3)
cv_x4 = cvs(cols_x4)
cv_ct1 = matriz_kc[col_ct1].std() / matriz_kc[col_ct1].mean()
cv_ct2 = matriz_kc[col_ct2].std() / matriz_kc[col_ct2].mean()
cv_mean = matriz_kc[col_mean].std() / matriz_kc[col_mean].mean()

mean_cv_x1 = np.mean(cv_x1)
mean_cv_x2 = np.mean(cv_x2)
mean_cv_x3 = np.mean(cv_x3)
means_cv = [mean_cv_x1, mean_cv_x2, mean_cv_x3, cv_x4[0]]

y_vals_cv = cv_x1 + cv_x2 + cv_x3 + cv_x4

if plot:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(pos,
           y_vals_cv,
           width=0.12,
           color='steelblue',
           alpha=0.7,
           edgecolor='black')
    ax.axhline(cv_ct1,
               color='black',
               linestyle='--',
               linewidth=1.5,
               label=f'CT1 (CV={cv_ct1:.4f})')
    ax.axhline(cv_ct2,
               color='gray',
               linestyle='--',
               linewidth=1.5,
               label=f'CT2 (CV={cv_ct2:.4f})')
    ax.axhline(cv_mean,
               color='green',
               linestyle='--',
               linewidth=1.5,
               label=f'Modelo (CV={cv_mean:.4f})')
    ax.plot([1, 2, 3, 4],
            means_cv,
            color='red',
            linestyle='--',
            marker='o',
            linewidth=1.5,
            label='Media por grupo')
    ax.set_xlabel('Cantidad de GTI promediadas')
    ax.set_ylabel('Coeficiente de variación (CV del Kc)')
    ax.set_title('CV del Kc según cantidad de sensores promediados')
    ax.set_xticks([1, 2, 3, 4])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()


def calcular_dkc(matriz_kc, tau=1):
    """
    Calcula la diferencia temporal del Kc con lag tau.
    Delta_kc(t) = kc(t + tau) - kc(t)
    """
    matriz_dkc = pd.DataFrame(index=matriz_kc.index)
    for col in matriz_kc.columns:
        nombre = col.replace('KC', 'DKC')
        matriz_dkc[nombre] = matriz_kc[col].diff(tau)
    return matriz_dkc


matriz_dkc = calcular_dkc(matriz_kc, tau=1)


# Std de cada columna de dkc
def stds(df, cols):
    return [df[c].std() for c in cols]


cols_dkc_x1 = [
    c for c in matriz_dkc.columns
    if c.startswith('DKC_CT') and ("NORTE" in c or "SUR" in c)
]
cols_dkc_x2 = [
    c for c in matriz_dkc.columns
    if c.startswith('DKC_AVG') and c.count('CT') == 2
]
cols_dkc_x3 = [
    c for c in matriz_dkc.columns
    if c.startswith('DKC_AVG') and c.count('CT') == 3
]
cols_dkc_x4 = ['DKC_AVG_TOTAL']
col_dkc_ct1 = 'DKC_CT1'
col_dkc_ct2 = 'DKC_CT2'
col_dkc_mean = 'AVG_MODELO'

std_dkc_x1 = stds(matriz_dkc, cols_dkc_x1)
std_dkc_x2 = stds(matriz_dkc, cols_dkc_x2)
std_dkc_x3 = stds(matriz_dkc, cols_dkc_x3)
std_dkc_x4 = stds(matriz_dkc, cols_dkc_x4)
std_dkc_ct1 = matriz_dkc[col_dkc_ct1].std()
std_dkc_ct2 = matriz_dkc[col_dkc_ct2].std()
std_dkc_mean = matriz_dkc[col_dkc_mean].std()
# Medias de dkc por grupo
mean_dkc_x1 = np.mean(std_dkc_x1)
mean_dkc_x2 = np.mean(std_dkc_x2)
mean_dkc_x3 = np.mean(std_dkc_x3)
means_dkc = [mean_dkc_x1, mean_dkc_x2, mean_dkc_x3, std_dkc_x4[0]]

# Armar datos para el plot de dkc
y_vals_dkc = std_dkc_x1 + std_dkc_x2 + std_dkc_x3 + std_dkc_x4

# Offsets (mismos que antes)
offsets_dkc_x1 = calcular_offsets(len(std_dkc_x1))
offsets_dkc_x2 = calcular_offsets(len(std_dkc_x2))
offsets_dkc_x3 = calcular_offsets(len(std_dkc_x3))
offsets_dkc_x4 = calcular_offsets(len(std_dkc_x4))

pos_dkc = ([1 + o for o in offsets_dkc_x1] + [2 + o for o in offsets_dkc_x2] +
           [3 + o for o in offsets_dkc_x3] + [4 + o for o in offsets_dkc_x4])

if plot:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(pos_dkc,
           y_vals_dkc,
           width=0.12,
           color='steelblue',
           alpha=0.7,
           edgecolor='black')
    ax.axhline(std_dkc_ct1,
               color='black',
               linestyle='--',
               linewidth=1.5,
               label=f'CT1 (σ={std_dkc_ct1:.4f})')
    ax.axhline(std_dkc_ct2,
               color='gray',
               linestyle='--',
               linewidth=1.5,
               label=f'CT2 (σ={std_dkc_ct2:.4f})')
    ax.axhline(std_dkc_mean,
               color='green',
               linestyle='--',
               linewidth=1.5,
               label=f'Modelo (σ={std_dkc_mean:.4f})')
    ax.plot([1, 2, 3, 4],
            means_dkc,
            color='red',
            linestyle='--',
            marker='o',
            linewidth=1.5,
            label='Media por grupo')
    ax.set_xlabel('Cantidad de GTI promediadas')
    ax.set_ylabel('Variabilidad (σ del ΔKc)')
    ax.set_title('Variabilidad del ΔKc según cantidad de sensores promediados')
    ax.set_xticks([1, 2, 3, 4])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()
