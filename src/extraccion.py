"""Calcula (y guarda en caché) los atributos de todas las fotos.

Extraer atributos es lo único lento del proyecto (leer ~150 fotos grandes), así
que el resultado se guarda en datos/cache/ y las libretas lo reutilizan.
"""
from __future__ import annotations

import hashlib
import os
from multiprocessing import Pool

import pandas as pd
from PIL import Image

from . import datos
from .atributos import calcular_atributos
from .config import CACHE, PPM_COMUN
from .imagenes import preparar_foto


def tabla_fotos() -> pd.DataFrame:
    """Todas las fotos (train + test) con su cámara, id y px/mm efectivo."""
    etiquetas = datos.cargar_etiquetas()
    prueba = datos.cargar_ids_prueba()
    tabla_ppm = datos.cargar_ppm()
    fotos = pd.concat([
        datos.listar_fotos("train", etiquetas["sample_id"].tolist()),
        datos.listar_fotos("test", prueba["sample_id"].tolist()),
    ], ignore_index=True)
    lados = []
    for r in fotos.itertuples():
        with Image.open(r.ruta) as im:  # solo lee el encabezado, es rápido
            lados.append(max(im.size))
    fotos["lado_largo_px"] = lados
    fotos["ppm"] = [datos.ppm_efectivo(c, l, tabla_ppm) for c, l in zip(fotos.camara, fotos.lado_largo_px)]
    fotos["grupo_letra"] = fotos["sample_id"].map(datos.grupo_letra)
    return fotos


def _una_foto(args):
    ruta, ppm, recorte, jpeg = args
    img = preparar_foto(ruta, ppm, recorte=recorte, jpeg=jpeg)
    att = calcular_atributos(img)
    att["alto_mm"], att["ancho_mm"] = img.shape[0] / PPM_COMUN, img.shape[1] / PPM_COMUN
    return att


def extraer(fotos: pd.DataFrame, recorte: str = "charola", jpeg: int | None = None,
            n_jobs: int | None = None, usar_cache: bool = True) -> pd.DataFrame:
    """Devuelve `fotos` + una columna por atributo. Se cachea por configuración."""
    clave = hashlib.md5(("|".join(fotos["ruta"]) + f"{recorte}{jpeg}{PPM_COMUN}v1").encode()).hexdigest()[:10]
    ruta_cache = CACHE / f"atributos_{recorte}_jpeg{jpeg}_{clave}.pkl"
    if usar_cache and ruta_cache.exists():
        return pd.read_pickle(ruta_cache)
    tareas = [(r, p, recorte, jpeg) for r, p in zip(fotos["ruta"], fotos["ppm"])]
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    if n_jobs > 1:
        with Pool(n_jobs) as pool:
            filas = pool.map(_una_foto, tareas)
    else:
        filas = [_una_foto(t) for t in tareas]
    df = pd.concat([fotos.reset_index(drop=True), pd.DataFrame(filas)], axis=1)
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_pickle(ruta_cache)
    return df
