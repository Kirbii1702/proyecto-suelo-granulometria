"""Métrica de la competencia y utilidades para dejar curvas válidas.

La métrica es la distancia de Wasserstein-1 (Earth Mover's Distance) entre la
curva verdadera F y la predicha F̂, con el eje de diámetros en escala log10:

    EMD = sum_{i=1..10} |F_i - F̂_i| * (log10 d_{i+1} - log10 d_i)

Geométricamente es el área entre las dos curvas acumuladas dibujadas sobre un
eje logarítmico. Va de 0 (perfecta) a 500 (100 % de error en las 5 décadas).

Nota: la fórmula exacta de Kaggle está en una imagen; esta versión (regla del
punto izquierdo) reproduce el rango [0, 500] que describe la página y es la que
usan las libretas públicas. En el último punto (200 mm) ambas curvas valen 100,
así que no aporta error.
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression

from .config import PESOS_LOG


def emd_por_muestra(y_true, y_pred) -> np.ndarray:
    """EMD de cada muestra. y_true, y_pred: arreglos (n, 11) en porcentaje."""
    y_true = np.atleast_2d(np.asarray(y_true, dtype=float))
    y_pred = np.atleast_2d(np.asarray(y_pred, dtype=float))
    return (np.abs(y_true - y_pred)[:, :-1] * PESOS_LOG).sum(axis=1)


def emd(y_true, y_pred) -> float:
    """Métrica de la competencia: promedio de la EMD sobre las muestras."""
    return float(emd_por_muestra(y_true, y_pred).mean())


def proyectar_curvas(y) -> np.ndarray:
    """Convierte cualquier predicción en una curva que Kaggle acepta.

    1. Regresión isotónica por renglón: la curva no decreciente más cercana
       (en mínimos cuadrados) a la predicción.
    2. Recorta a [0, 100].
    3. Fuerza 100 en 200 mm (y por monotonía nada lo puede superar).
    """
    y = np.atleast_2d(np.asarray(y, dtype=float)).copy()
    x = np.arange(y.shape[1])
    iso = IsotonicRegression(increasing=True)
    for i in range(len(y)):
        y[i] = iso.fit_transform(x, y[i])
    y = np.clip(y, 0.0, 100.0)
    y[:, -1] = 100.0
    return np.maximum.accumulate(y, axis=1)


def es_valida(y) -> bool:
    """Revisa las reglas de Kaggle: [0,100], no decreciente y 100 al final."""
    y = np.atleast_2d(np.asarray(y, dtype=float))
    return bool(
        np.all((y >= 0) & (y <= 100))
        and np.all(np.diff(y, axis=1) >= -1e-9)
        and np.allclose(y[:, -1], 100.0)
    )
