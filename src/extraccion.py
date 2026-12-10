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
    ruta, ppm, recorte, jpeg, aumento, parches = args
    img = preparar_foto(ruta, ppm, recorte=recorte, jpeg=jpeg, aumento=aumento)
    h, w = img.shape[:2]
    # parches = n: se parte la foto en una cuadrícula n x n y cada parche es un renglón
    # (n = 1 es la foto completa). Más renglones por muestra, sin más fotos.
    trozos = [img[i * h // parches:(i + 1) * h // parches, j * w // parches:(j + 1) * w // parches]
              for i in range(parches) for j in range(parches)]
    filas = []
    for t in trozos:
        att = calcular_atributos(t)
        att["alto_mm"], att["ancho_mm"] = t.shape[0] / PPM_COMUN, t.shape[1] / PPM_COMUN
        filas.append(att)
    return filas


def extraer(fotos: pd.DataFrame, recorte: str = "charola", jpeg: int | None = None,
            n_jobs: int | None = None, usar_cache: bool = True, aug: tuple = (),
            parches: int = 1) -> pd.DataFrame:
    """Devuelve `fotos` + una columna por atributo. Se cachea por configuración.

    `aug` es una tupla de tipos de aumentación (ver `imagenes.TIPOS_AUMENTO`): por
    cada tipo se agrega, solo para las fotos de entrenamiento, una copia modificada
    (columna `aug` = True). Esas filas sirven para entrenar; la validación las excluye
    de los pliegues de prueba.
    """
    aug = tuple(aug)
    sufijo = "v2aug" + "+".join(aug) if aug else "v1"  # v2: cambió el generador de aumentaciones
    if parches > 1:
        sufijo += f"p{parches}"  # sin aug la clave es la de antes (caché válida)
    clave = hashlib.md5(("|".join(fotos["ruta"]) + f"{recorte}{jpeg}{PPM_COMUN}{sufijo}").encode()).hexdigest()[:10]
    ruta_cache = CACHE / f"atributos_{recorte}_jpeg{jpeg}_{clave}.pkl"
    if usar_cache and ruta_cache.exists():
        df = pd.read_pickle(ruta_cache)
        if "aug" not in df.columns:  # cachés anteriores a la aumentación: todo es original
            df["aug"] = False
        return df
    base =fotos.reset_index(drop=True)
    tareas, origen, es_aug = [], [], []
    for i, r in base.iterrows():
        copias = [None, *aug] if r["split"] == "train" else [None]
        for tipo in copias:
            tareas.append((r["ruta"], r["ppm"], recorte, jpeg, tipo, parches))
            origen.append(i)
            es_aug.append(tipo is not None)
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    if n_jobs > 1:
        with Pool(n_jobs) as pool:
            por_tarea = pool.map(_una_foto, tareas)
    else:
        por_tarea = [_una_foto(t) for t in tareas]
    # una tarea devuelve un renglón por parche: se repiten sus metadatos
    filas, idx, aug_filas, n_parche = [], [], [], []
    for o, a, lista in zip(origen, es_aug, por_tarea):
        for p, att in enumerate(lista):
            filas.append(att); idx.append(o); aug_filas.append(a); n_parche.append(p)
    meta = base.loc[idx].reset_index(drop=True)
    meta["aug"] = aug_filas
    meta["parche"] = n_parche
    df = pd.concat([meta, pd.DataFrame(filas)], axis=1)
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_pickle(ruta_cache)
    return df
