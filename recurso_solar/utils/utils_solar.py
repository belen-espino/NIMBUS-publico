import numpy as np
import pandas as pd


def fraccion_difusa_ruiz_arias(kt,
                               m,
                               a0: float = 0.97,
                               a1: float = -1.11,
                               a2: float = 3.38,
                               a3: float = -5.84,
                               a4: float = -0.13):
    """
    Calcula la fracción difusa de la irradiancia solar según el modelo de Ruiz-Arias.

    Utiliza una función doble exponencial para estimar la proporción de radiación
    difusa respecto a la radiación global horizontal.

    Parameters
    ----------
    kt : float or array-like
        Índice de claridad (clearness index)
    m : float or array-like
        Masa de aire óptica (air mass)
    a0 : float, optional
        Coeficiente de ajuste del modelo. Por defecto 0.97.
    a1 : float, optional
        Coeficiente de ajuste del modelo. Por defecto -1.11.
    a2 : float, optional
        Coeficiente de ajuste del modelo. Por defecto 3.38.
    a3 : float, optional
        Coeficiente de ajuste del modelo. Por defecto -5.84.
    a4 : float, optional
        Coeficiente de ajuste del modelo. Por defecto -0.13.

    Returns
    -------
    fd : float or array-like
        Fracción difusa de la irradiancia solar. Valores entre 0 y 1,
        donde 1 indica radiación completamente difusa.

    Notes
    -----
    El modelo responde a la ecuación:

        fd = a0 + a1 * exp(-exp(a2 + a3 * kt + a4 * m))
    """

    fd = a0 + a1 * np.exp(-np.exp(a2 + a3 * kt + a4 * m))
    return fd


Sa = 1361


def limite_GHI(cosz):
    return Sa * 1.2 * cosz**1.2 + 50


def filtro_GHI(GHI, cosz):
    """
    Aplica un filtro de GHI usando el criterio de valores extremadamente raros de BSRN.

    Parameters
    ----------
    GHI : array-like
        Valores de la Irradiancia Global Horizontal (Global Horizontal Irradiance).
    cosz : array-like
        Valores del coseno del ángulo cenital.

    Returns
    -------
    MSK : array-like
        Máscara booleana indicando los valores de GHI que pasan el filtro.

    Notes
    -----
    El filtro se basa en dos condiciones:
    1. `GHI >= -2`
    2. `GHI <= Sa * 1.2 * cosz**1.2 + 50`

    Donde Sa = 1361.

    Examples
    --------
    >>> GHI = np.array([100, 200, 300])
    >>> cosz = np.array([0.5, 0.6, 0.7])
    >>> filtro_GHI(GHI, cosz)
    array([ True,  True, False])
    """
    condicion1 = GHI >= 0
    condicion2 = GHI <= Sa * 1.2 * cosz**1.2 + 50

    MSK = condicion1 & condicion2
    return MSK


def TL_media_Sur(mes):
    match mes:
        case 1:
            return 3.037
        case 2:
            return 2.964
        case 3:
            return 2.839
        case 4:
            return 2.659
        case 5:
            return 2.568
        case 6:
            return 2.434
        case 7:
            return 2.450
        case 8:
            return 2.560
        case 9:
            return 2.722
        case 10:
            return 2.729
        case 11:
            return 2.908
        case 12:
            return 2.963
        case _:
            raise ValueError('mes debe ser un numero entre 1 y 12')


def TL_media_Norte(mes):
    match mes:
        case 1:
            return 3.127
        case 2:
            return 3.132
        case 3:
            return 2.977
        case 4:
            return 2.775
        case 5:
            return 2.706
        case 6:
            return 2.553
        case 7:
            return 2.595
        case 8:
            return 2.648
        case 9:
            return 2.852
        case 10:
            return 2.872
        case 11:
            return 2.969
        case 12:
            return 2.998
        case _:
            raise ValueError('mes debe ser un numero entre 1 y 12')


def Kr(m):
    """
    Calcula atmosfera de Rayleigh en función de la masa de aire.

    Parameters:
    m (pd.Series): La masa de aire.

    Returns:
    pd.Series: El coeficiente de Rayleigh.

    Example:
    m = pd.Series([10.5, 11.2, 12.3])
    kr = Kr(m)
    print(kr)
    """
    #TODO: Preguntarle a Agustin por que es 10.4 y no 10.6 como en las notas
    condicion = m <= 20
    aux_1 = 6.6296 + 1.7513 * m - 0.1202 * m**2 + 0.0065 * m**3 - 0.00013 * m**4
    aux_2 = 10.4 + 0.718 * m
    aux = np.where(condicion, aux_1, aux_2)
    return 1 / aux


def directa_ESRA(m, kr, TL, Fn):
    """
    Calcula la componente directa de la radiación solar utilizando el modelo ESRA.

    Parameters:
    m (pd.Series): La masa de aire.
    kr (pd.Series): Atmosfera de Rayleigh.
    TL (pd.Series): La turbidez de Linke.
    Fn (pd.Series): El factor de correccion orbital.

    Returns:
    pd.Series: La componente directa de la radiación solar.

    Example:
    m = pd.Series([10.5, 11.2, 12.3])
    kr = Kr(m)
    TL = pd.Series([2.0, 1.8, 2.1])
    Fn = pd.Series([0.9, 0.95, 0.85])
    directa = directa_ESRA(m, kr, TL, Fn)
    print(directa)
    """
    return 1361 * Fn * np.exp(-m * kr * TL)


def difusa_ESRA(TL, Fn, cosz):
    """
    Calcula la componente difusa de la radiación solar utilizando el modelo ESRA.

    Parameters:
    TL (pd.Series): La turbidez de Linke.
    Fn (pd.Series): El factor de correcion orbital.
    cosz (pd.Series): El coseno del ángulo zenital solar.

    Returns:
    pd.Series: La componente difusa de la radiación solar.

    Example:
    TL = pd.Series([2.0, 1.8, 2.1])
    Fn = pd.Series([0.9, 0.95, 0.85])
    cosz = pd.Series([0.5, 0.6, 0.7])
    difusa = difusa_ESRA(TL, Fn, cosz)
    print(difusa)
    """
    TLv = TL / 0.8662
    Tz = -1.5843e-2 + 3.0543e-2 * TLv + 3.797e-4 * TLv**2

    # Definir las variables A0, A1 y A2 con las expresiones dadas
    A0 = 2.6463e-1 - 6.1581e-2 * TLv + 3.1408e-3 * TLv**2
    A0.loc[A0 * Tz < 2e-3] = 2e-3 / Tz
    A1 = 2.0402 + 1.8945e-2 * TLv - 1.1161e-2 * TLv**2
    A2 = -1.3025 + 3.9231e-2 * TLv + 8.5079e-3 * TLv**2

    Fd = A0 + A1 * cosz + A2 * cosz**2

    return 1361 * Fn * Tz * Fd


def modelo_ESRA(m, kr, TL, Fn, cosz):
    """
    Genera la estimación con el modelo ESRA.

    Parameters:
    m (pd.Series): La masa de aire.
    kr (pd.Series): atmosfera de Rayleigh.
    TL (pd.Series): La turbidez de Linke.
    Fn (pd.Series): El factor de correccion orbital.
    cosz (pd.Series): El coseno del ángulo zenital solar.

    Returns:
    Tuple[pd.Series, pd.Series, pd.Series]: Un tuple que contiene la radiación global horizontal, la componente directa y la componente difusa de la radiación solar.

    Example:
    m = pd.Series([10.5, 11.2, 12.3])
    kr = Kr(m)
    TL = pd.Series([2.0, 1.8, 2.1])
    Fn = pd.Series([0.9, 0.95, 0.85])
    cosz = pd.Series([0.5, 0.6, 0.7])
    ghi, directa, difusa = modelo_ESRA(m, kr, TL, Fn, cosz)
    print(ghi)
    """
    directa = directa_ESRA(m, kr, TL, Fn)
    directa[directa < 0] = 0
    directa_h = directa * cosz
    directa_h[directa_h < 0] = 0

    difusa = difusa_ESRA(TL, Fn, cosz)
    difusa[difusa < 0] = 0

    ghi = directa_h + difusa

    return ghi, directa, difusa


# ---------------------------------------------------------------------------
# Mediodía solar teórico (ecuación del tiempo)
# ---------------------------------------------------------------------------
def mediodia_solar(fecha, lon_deg, utc_offset=-3):
    """
    Devuelve el instante (hora reloj local) del mediodía solar para una fecha
    dada, usando la ecuación del tiempo.

    Parameters
    ----------
    fecha : pd.Timestamp
        Día para el que se calcula el mediodía solar.
    lon_deg : float
        Longitud del sitio, negativa al oeste de Greenwich (Montevideo ≈ -56).
    utc_offset : int
        Offset de zona horaria local respecto a UTC (Uruguay: -3).
    """
    n = fecha.dayofyear
    B = np.deg2rad(360 / 365 * (n - 81))
    EoT = 9.87 * np.sin(2 * B) - 7.53 * np.cos(B) - 1.5 * np.sin(B)  # min
    LSTM = 15 * utc_offset  # meridiano horario (UTC-3 -> -45°)
    TC = 4 * (lon_deg - LSTM) + EoT  # corrección temporal, en minutos
    minutos_noon = 12 * 60 - TC  # hora reloj local del tránsito
    return fecha.normalize() + pd.Timedelta(minutes=minutos_noon)
