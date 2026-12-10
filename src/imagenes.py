"""Lectura y normalización de fotos: recorte de la charola y escala física común.

Después de `preparar_foto` todas las imágenes tienen PPM_COMUN píxeles por
milímetro, así que un grano de 2 mm mide ~9 px en cualquier foto, venga de la
cámara que venga. Es el paso más importante contra el cambio de cámara entre
entrenamiento y prueba.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import PPM_COMUN


def leer_rgb(ruta: str) -> np.ndarray:
    # cv2.imread falla en Windows con rutas que tienen acentos o "ü" (p. ej. "Münster"),
    # así que leemos los bytes con numpy y los decodificamos. También respeta EXIF.
    datos = np.fromfile(ruta, dtype=np.uint8)
    img = cv2.imdecode(datos, cv2.IMREAD_COLOR) if datos.size else None
    if img is None:
        raise IOError(f"No pude leer {ruta}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def recortar_centro(img: np.ndarray, fraccion: float = 0.6) -> np.ndarray:
    """Recorte central: se queda con `fraccion` del ancho y del alto."""
    h, w = img.shape[:2]
    dh, dw = int(h * (1 - fraccion) / 2), int(w * (1 - fraccion) / 2)
    return img[dh:h - dh, dw:w - dw]


def recortar_charola(img: np.ndarray, ocupacion: float = 0.5, margen: float = 0.03) -> np.ndarray:
    """Recorta la zona de suelo buscando píxeles de color parecido al centro.

    Idea adaptada de la libreta pública de Sadam Torres
    (https://www.kaggle.com/code/sadamtorres/soil-psd-physics-not-deep-learning):
    1. se trabaja en una versión pequeña y suavizada en espacio Lab;
    2. "suelo" = píxeles cuyo color está cerca de la mediana del centro;
    3. desde el centro se expanden filas/columnas mientras sigan siendo suelo
       en más de `ocupacion` de sus píxeles;
    4. se quita un margen para evitar la sombra del borde de la charola.
    Si el resultado es absurdo (muy chico) se regresa al recorte central.
    """
    h, w = img.shape[:2]
    s = 400 / max(h, w)
    peq = cv2.GaussianBlur(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (0, 0), 3)
    lab = cv2.cvtColor(peq, cv2.COLOR_RGB2LAB).astype(np.float32)
    hh, ww = lab.shape[:2]
    centro = lab[int(.3 * hh):int(.7 * hh), int(.3 * ww):int(.7 * ww)].reshape(-1, 3)
    med = np.median(centro, axis=0)
    dist = np.linalg.norm(lab - med, axis=2)
    umbral = max(np.percentile(np.linalg.norm(centro - med, axis=1), 95) * 1.5, 12)
    suelo = dist < umbral
    filas, cols = suelo.mean(1), suelo.mean(0)

    def expandir(v, c):
        a = b = c
        while a > 0 and v[a - 1] > ocupacion:
            a -= 1
        while b < len(v) - 1 and v[b + 1] > ocupacion:
            b += 1
        return a, b

    y0, y1 = expandir(filas, hh // 2)
    x0, x1 = expandir(cols, ww // 2)
    y0, y1, x0, x1 = int(y0 / s), int((y1 + 1) / s), int(x0 / s), int((x1 + 1) / s)
    my, mx = int((y1 - y0) * margen), int((x1 - x0) * margen)
    rec = img[y0 + my:y1 - my, x0 + mx:x1 - mx]
    if rec.shape[0] < 0.25 * h or rec.shape[1] < 0.25 * w:
        return recortar_centro(img)
    return rec


def reescalar(img: np.ndarray, ppm_origen: float, ppm_destino: float = PPM_COMUN) -> np.ndarray:
    """Lleva la foto a `ppm_destino` px/mm. INTER_AREA promedia al reducir (no
    genera aliasing), que es lo que hace una cámara de menor resolución."""
    f = ppm_destino / ppm_origen
    interp = cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, None, fx=f, fy=f, interpolation=interp)


def recomprimir_jpeg(img: np.ndarray, calidad: int = 75) -> np.ndarray:
    """Pasa la imagen por JPEG para imitar la compresión de las fotos de
    entrenamiento (las de prueba vienen sin reducir ni recomprimir)."""
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, int(calidad)])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def preparar_foto(ruta: str, ppm_foto: float, recorte: str = "charola",
                  jpeg: int | None = None) -> np.ndarray:
    """Lee, recorta y lleva a la escala común. Devuelve RGB uint8."""
    img = leer_rgb(ruta)
    img = recortar_charola(img) if recorte == "charola" else recortar_centro(img)
    img = reescalar(img, ppm_foto)
    if jpeg:
        img = recomprimir_jpeg(img, jpeg)
    return img
