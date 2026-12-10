"""Atributos de textura y color en UNIDADES FÍSICAS (milímetros).

Intuición: una arena gruesa produce variaciones de intensidad a escala de
1-2 mm (cada grano es una "mancha"); una grava, a escala de 5-20 mm; un limo
o una arcilla se ve liso a 4.5 px/mm (sus granos son más chicos que un píxel)
y se distingue sobre todo por el color y por la textura fina. Como todas las
fotos ya están a la misma escala física (imagenes.PPM_COMUN), las escalas de
abajo están en mm y significan lo mismo en todas las cámaras.

Grupos (se pueden apagar uno por uno para medir su aporte):
    dog    energía de diferencias de gaussianas por banda de tamaño (mm)
    fft    espectro de potencia radial por banda de frecuencia (ciclos/mm)
    std    desviación estándar local en ventanas de 1 a 16 mm
    grad   estadísticas de la magnitud del gradiente
    lbp    histograma de patrones binarios locales (micro-textura)
    glcm   matriz de co-ocurrencia de grises (contraste, homogeneidad, ...)
    color  medias y dispersiones en Lab y saturación
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from .config import PPM_COMUN

GRUPOS = ("dog", "fft", "std", "grad", "lbp", "glcm", "color")
SIGMAS_MM = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
VENTANAS_MM = (1, 2, 4, 8, 16)


def _gris_estandarizado(rgb: np.ndarray) -> np.ndarray:
    """Gris con media 0 y varianza 1: quita brillo y contraste globales, que
    dependen de la cámara y de la luz, no del suelo."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return (g - g.mean()) / (g.std() + 1e-6)


def att_dog(g: np.ndarray) -> dict:
    """Fracción de la varianza de la imagen en cada banda de tamaño.

    G_s = imagen suavizada con una gaussiana de sigma s (en px = s_mm*ppm).
    DoG(s1, s2) = G_s1 - G_s2 contiene las estructuras de tamaño entre s1 y s2.
    Su energía (media del cuadrado) normalizada a que sumen 1 da una especie de
    "distribución de tamaños de textura" — análoga a la curva que se predice.
    """
    sig_px = np.r_[0, SIGMAS_MM * PPM_COMUN]
    e = []
    for s1, s2 in zip(sig_px[:-1], sig_px[1:]):
        # Truco de velocidad: para escalas grandes se reduce la imagen por un
        # factor f (promediando) y se usan sigmas s/f; la energía de la banda
        # casi no cambia porque esas estructuras son mucho más grandes que f px.
        f = max(1, int(s1 / 2))
        gf = cv2.resize(g, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA) if f > 1 else g
        a = cv2.GaussianBlur(gf, (0, 0), s1 / f) if s1 > 0 else gf
        b = cv2.GaussianBlur(gf, (0, 0), s2 / f)
        e.append(np.mean((a - b) ** 2))
    e = np.array(e)
    frac = e / (e.sum() + 1e-12)
    out = {f"dog_{s:g}mm": v for s, v in zip(np.r_[0, SIGMAS_MM[:-1]], frac)}
    # tamaño "promedio" de textura: centro de masa en log(sigma)
    ls = np.log2(np.r_[SIGMAS_MM[0] / 2, SIGMAS_MM[:-1]])
    out["dog_centro_log2mm"] = float((frac * ls).sum())
    return out


def att_fft(g: np.ndarray, n: int = 512) -> dict:
    """Espectro de potencia radial promediado en bandas de ciclos/mm.

    Se toman ventanas cuadradas de n px (con ventana de Hann para evitar bordes),
    se promedia |FFT|^2 y se integra en anillos de frecuencia.
    """
    h, w = g.shape
    n = min(n, h, w) // 2 * 2
    han = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    P = np.zeros((n, n), np.float64)
    k = 0
    for y in range(0, h - n + 1, n):
        for x in range(0, w - n + 1, n):
            P += np.abs(np.fft.fftshift(np.fft.fft2(g[y:y + n, x:x + n] * han))) ** 2
            k += 1
    P /= max(k, 1)
    yy, xx = np.indices((n, n)) - n // 2
    f = np.hypot(yy, xx) / n * PPM_COMUN  # ciclos por mm
    bordes = np.array([1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, PPM_COMUN / 2])
    pot = np.array([P[(f >= a) & (f < b)].sum() for a, b in zip(bordes[:-1], bordes[1:])])
    frac = pot / (pot.sum() + 1e-12)
    out = {f"fft_{1/b:.2g}-{1/a:.2g}mm": v for a, b, v in zip(bordes[:-1], bordes[1:], frac)}
    # pendiente del espectro (log-log): texturas gruesas -> pendiente más negativa
    m = (f > bordes[0]) & (f < bordes[-1]) & (P > 0)
    out["fft_pendiente"] = float(np.polyfit(np.log(f[m]), np.log(P[m]), 1)[0])
    return out


def att_std(g: np.ndarray) -> dict:
    """Media de la desviación estándar local en ventanas de 1 a 16 mm."""
    out = {}
    for v in VENTANAS_MM:
        k = max(3, int(round(v * PPM_COMUN)) | 1)
        m = cv2.blur(g, (k, k))
        m2 = cv2.blur(g * g, (k, k))
        out[f"std_{v}mm"] = float(np.sqrt(np.clip(m2 - m * m, 0, None)).mean())
    return out


def att_grad(g: np.ndarray) -> dict:
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    p = np.percentile(mag, [10, 50, 90])
    return {"grad_media": float(mag.mean()), "grad_p10": p[0], "grad_p50": p[1], "grad_p90": p[2],
            "grad_cv": float(mag.std() / (mag.mean() + 1e-6))}


def att_lbp(g: np.ndarray) -> dict:
    """LBP 'uniforme' (P=8) a radios de 1 y 3 px (~0.2 y ~0.7 mm)."""
    g8 = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    out = {}
    for r in (1, 3):
        lbp = local_binary_pattern(g8, P=8, R=r, method="uniform")
        hist, _ = np.histogram(lbp, bins=np.arange(11), density=True)
        out.update({f"lbp_r{r}_{i}": v for i, v in enumerate(hist)})
    return out


def att_glcm(g: np.ndarray, niveles: int = 32) -> dict:
    g8 = np.clip((g * 40 + 128), 0, 255).astype(np.uint8) // (256 // niveles)
    # submuestreo para que sea rápido: un píxel de cada 2
    M = graycomatrix(g8[::2, ::2], distances=[1, 2, 4, 8], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=niveles, symmetric=True, normed=True)
    out = {}
    for prop in ("contrast", "homogeneity", "energy", "correlation"):
        v = graycoprops(M, prop).mean(axis=1)  # promedio sobre ángulos
        out.update({f"glcm_{prop}_d{d}": x for d, x in zip([1, 2, 4, 8], v)})
    return out


def att_color(rgb: np.ndarray) -> dict:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    out = {}
    for i, c in enumerate("Lab"):
        out[f"color_{c}_media"] = float(lab[..., i].mean())
        out[f"color_{c}_std"] = float(lab[..., i].std())
    out["color_sat_media"] = float(hsv[..., 1].mean())
    return out


def calcular_atributos(rgb: np.ndarray, grupos=GRUPOS) -> dict:
    """Todos los atributos de una foto ya normalizada (escala común)."""
    g = _gris_estandarizado(rgb)
    out = {}
    if "dog" in grupos:
        out.update(att_dog(g))
    if "fft" in grupos:
        out.update(att_fft(g))
    if "std" in grupos:
        out.update(att_std(g))
    if "grad" in grupos:
        out.update(att_grad(g))
    if "lbp" in grupos:
        out.update(att_lbp(g))
    if "glcm" in grupos:
        out.update(att_glcm(g))
    if "color" in grupos:
        out.update(att_color(rgb))
    return {k: float(v) for k, v in out.items()}


def columnas_de(df_cols, grupos) -> list[str]:
    """Columnas de atributos que pertenecen a los grupos pedidos."""
    return [c for c in df_cols if c.split("_")[0] in grupos]
