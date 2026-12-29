import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del proyecto
import rutas

import pandas as pd
import numpy as np
from recurso_solar.utils.utils_general import calcular_metricas
import matplotlib.pyplot as plt

CT = 'CT2'
# df_gti = pd.read_csv(
#     f'./Datos/Datos_procesados/GTI_mcclear_diferentes_modelo_{CT}_v_shift2.csv',
#     index_col=0)

df_gti = pd.read_csv(
    rutas.DATOS_PROCESADOS / 'GTI_mcclear_diferentes_modelo_CT2_NORTE_v_shift2.csv',
    index_col=0)
df_gti.index = pd.to_datetime(df_gti.index)
print(df_gti.head())
models = [
    'isotropic', 'klucher', 'haydavies', 'reindl', 'king', 'perez',
    'perez-driesse'
]
# models = ['perez-driesse']
# model = 'perez-driesse'
from sklearn.linear_model import LinearRegression

GTI_medido = df_gti[f'medido_{CT}_NORTE']
for model in models:
    print(f"\nModelo: {model}")
    GTI_modelado = df_gti[f'{model}']
    # Ajustar recta: GTI_medido = a * GTI_modelado + b
    mask = ~np.isnan(GTI_modelado) & ~np.isnan(GTI_medido)
    reg = LinearRegression()
    reg.fit(GTI_modelado[mask].values.reshape(-1, 1), GTI_medido[mask].values)

    a = reg.coef_[0]
    b = reg.intercept_

    # Corregir modelo
    GTI_corregido = a * GTI_modelado + b
    GTI_corregido[GTI_corregido < 0] = 0  # Eliminar valores negativos

    # Calcular métricas
    metrics = calcular_metricas(GTI_medido[mask], GTI_corregido[mask])
    print(metrics)
    print(len(df_gti))
    plt.figure(figsize=(10, 6))
    plt.scatter(df_gti.index, GTI_medido, label='GTI Medido', s=5)
    plt.scatter(df_gti.index,
                GTI_modelado,
                label=f'GTI Modelado ({model})',
                s=5)
    plt.scatter(df_gti.index,
                GTI_corregido,
                label=f'GTI Corregido ({model})',
                s=5)
    plt.xlabel('Fecha')
    plt.ylabel('GTI (W/m²)')
    plt.title(f'GTI Medido vs Modelado vs Corregido - {model}')
    plt.legend()
    plt.grid()

    plt.figure(figsize=(10, 6))
    plt.scatter(GTI_medido,
                GTI_modelado,
                label='Antes de corrección',
                alpha=0.5,
                s=3)
    plt.scatter(GTI_medido,
                GTI_corregido,
                label='Después de corrección',
                alpha=0.5,
                s=3)
    plt.scatter(GTI_medido, GTI_medido, label='Ideal', color='black', s=1)
    plt.xlabel('GTI Medido (W/m²)')
    plt.ylabel('GTI Modelado (W/m²)')
    plt.title(f'Comparación GTI Medido vs Modelado - {model}')
    plt.legend()
    plt.grid()
    plt.show(block=False)
    plt.pause(1)
    plt.close('all')
