"""Constantes compartidas por todo el proyecto.

Todo lo que se "decide" una sola vez (rutas, puntos de la curva, semilla,
resolución común) vive aquí para que las libretas y el pipeline usen lo mismo.
"""
from pathlib import Path
import os

import numpy as np

# --- Rutas -----------------------------------------------------------------
RAIZ = Path(__file__).resolve().parents[1]
# Se puede cambiar con la variable de entorno SOIL_DATA_DIR (útil para pruebas
# con datos sintéticos o si los datos están en otro disco).
DATOS = Path(os.environ.get("SOIL_DATA_DIR", RAIZ / "datos" / "raw"))
CACHE = Path(os.environ.get("SOIL_CACHE_DIR", RAIZ / "datos" / "cache"))
FIGURAS = RAIZ / "figuras"
BITACORA = Path(os.environ.get("SOIL_BITACORA", RAIZ / "experimentos.csv"))

COMPETENCIA = "soil-grain-size-from-photos"

# --- La curva granulométrica ------------------------------------------------
# 11 diámetros fijos (mm) de DIN EN ISO 14688-1. La curva dice qué % de la masa
# es MÁS FINA que cada diámetro; es no decreciente y vale 100 en 200 mm.
SOPORTE = np.array([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2.0, 6.3, 20.0, 63.0, 200.0])
COLUMNAS = ["0.002", "0.0063", "0.02", "0.063", "0.2", "0.63", "2", "6.3", "20", "63", "200"]
# Ancho de cada intervalo en escala log10: es el peso de cada punto en la métrica.
PESOS_LOG = np.diff(np.log10(SOPORTE))

# --- Imágenes ----------------------------------------------------------------
# Resolución física común (píxeles por milímetro) a la que se llevan TODAS las
# fotos antes de calcular atributos. Las fotos de entrenamiento ya vienen
# reducidas a ~4.5 px/mm, así que no tiene sentido usar más: las de prueba (14-20
# px/mm) se reducen a ese mismo valor para que entrenamiento y prueba "vean" lo
# mismo.
PPM_COMUN = 4.5

# Respaldo si no se puede leer ppm_updated.csv: px/mm y lado largo nativo (px)
# de cada cámara. Valores tomados de la libreta pública de Sadam Torres
# (https://www.kaggle.com/code/sadamtorres/soil-psd-physics-not-deep-learning),
# que a su vez los lee de ppm_updated.csv. Verificar en 01-exploracion.
PPM_RESPALDO = {
    "Motorola_Edge": (11.492, 4000),
    "Samsung_A52": (26.33, 9248),
    "Motorola_Edge_60_fusion": (12.465, 4096),
    "iPhone14": (13.942, 4032),
    "iPhone_16": (19.525, 5712),
    "iPhone16": (19.525, 5712),
}

SEMILLA = 2026


def fijar_semillas(semilla: int = SEMILLA) -> None:
    """Fija las semillas de numpy y random para que todo sea reproducible."""
    import random

    random.seed(semilla)
    np.random.seed(semilla)
    os.environ["PYTHONHASHSEED"] = str(semilla)
