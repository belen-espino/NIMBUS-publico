import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def concatenar_dfs(ruta_csv: str, archivos: list, ruta_salida: str = None):
    """
    Lee múltiples archivos Excel desde una carpeta, los concatena en un único
    DataFrame y opcionalmente guarda el resultado en un archivo CSV.

    Args:
        ruta_csv (str): Ruta de la carpeta donde se encuentran los archivos Excel.
        archivos (list): Lista de nombres de archivos a procesar dentro de la carpeta.
            Solo se leerán aquellos que terminen con ".XLSX".
        ruta_salida (str, optional): Ruta donde se guardará el archivo CSV resultante.
            Si es None, el DataFrame concatenado no se guarda en disco.

    Returns:
        pandas.DataFrame: DataFrame que contiene la concatenación de todos los
        archivos Excel leídos.
    """
    dfs = []
    for filename in archivos:
        if filename.endswith(".XLSX"):
            # Leer el archivo CSV y agregarlo a la lista
            filepath = os.path.join(ruta_csv, filename)
            df = pd.read_excel(filepath)
            dfs.append(df)

    # Concatenar todos los DataFrames en uno solo
    df_completo = pd.concat(dfs, ignore_index=True)

    if ruta_salida:
        # Guardar el DataFrame completo en un archivo CSV
        df_completo.to_csv(ruta_salida, index=False)
    return df_completo


def calcular_metricas(medida, estimativo):
    """Calcula MBD, RMSD, sigma, rMBD, rRMSD, rSigma

    Args:
        medida (pd.Series): medidas en tierra
        estimativo (pd.Series): estimativos por satelite

    Returns:
        pd.Series: serie con las metricas
    """

    error = estimativo - medida

    media_medida = np.mean(medida)  # media de normalización

    MBD = np.mean(error)
    RMSD = np.sqrt(np.mean(error**2))
    sigma = np.sqrt(np.mean((error - MBD) ** 2))

    rMBD = (MBD / np.mean(medida)) * 100
    rRMSD = (RMSD / np.mean(medida)) * 100
    rSigma = (sigma / np.mean(medida)) * 100

    return pd.Series(
        {
            "MBD": MBD,
            "RMSD": RMSD,
            "\u03c3": sigma,  # \u03C3 es el unicode de sigma
            "rMBD": rMBD,
            "rRMSD": rRMSD,
            "r\u03c3": rSigma,
            "media": media_medida,
        }
    )


def set_plot_style(
    figsize=(10, 6),
    axis_labelsize=14,
    title_size=16,
    legend_size=12,
    tick_size=12,
    grid=True,
):

    plt.rc("figure", figsize=figsize)
    plt.rc("axes", labelsize=axis_labelsize, titlesize=title_size, grid=grid)
    plt.rc("legend", fontsize=legend_size)
    plt.rc("xtick", labelsize=tick_size)
    plt.rc("ytick", labelsize=tick_size)


from matplotlib.colors import LogNorm


def plot_scatter_histograma(
    x,
    y,
    xlabel: str,
    ylabel: str,
    figsize=(8, 6),
    ruta_fig: str = None,
    gridsize: int = 60,
    cmap: str = "magma",
    log_color: bool = True,
    mostrar_cbar: bool = True,
):
    """
    Scatter-histograma 2D (hexbin) con línea identidad 1:1.

    El color indica densidad de puntos: oscuro = pocos puntos,
    amarillo brillante = alta densidad (colormap 'magma').

    Parameters
    ----------
    x, y : array-like
        Datos a comparar (se descartan NaN/inf y pares incompletos).
    xlabel, ylabel : str
        Etiquetas de los ejes (admiten LaTeX, ej: r"$EM1_h$ (W/m$^2$)").
    figsize : tuple
        Tamaño de la figura.
    ruta_fig : str, optional
        Si se indica, guarda la figura en esa ruta (dpi=300).
    gridsize : int
        Número de hexágonos por fila. Más alto = grano más fino.
    cmap : str
        Mapa de colores. 'magma' -> brillante donde hay más densidad.
        Usar 'magma_r' para invertirlo.
    log_color : bool
        Escala logarítmica en el conteo (recomendado: evita que la
        diagonal sature todo el resto del gráfico).
    mostrar_cbar : bool
        Agrega barra de color con el número de puntos por hexágono.

    Returns
    -------
    fig, ax
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()

    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size == 0:
        raise ValueError("No hay pares (x, y) válidos para graficar.")

    fig, ax = plt.subplots(figsize=figsize)

    hb = ax.hexbin(
        x,
        y,
        gridsize=gridsize,
        cmap=cmap,
        norm=LogNorm() if log_color else None,
        mincnt=1,
        linewidths=0.0,
    )

    # Línea identidad 1:1
    lo = min(x.min(), y.min())
    hi = max(x.max(), y.max())
    margen = 0.03 * (hi - lo)
    lims = (lo - margen, hi + margen)
    ax.plot(lims, lims, ls="--", color="black", lw=1.2, zorder=3)

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.tick_params(labelsize=12)
    ax.grid(True, color="0.85", lw=0.6, zorder=0)
    ax.set_axisbelow(True)

    if mostrar_cbar:
        cb = fig.colorbar(hb, ax=ax, shrink=0.85, pad=0.02)
        cb.set_label("Nº de puntos", fontsize=12)

    fig.tight_layout()

    if ruta_fig:
        fig.savefig(ruta_fig, dpi=300, bbox_inches="tight")

    fig.show()
