"""Esquemas de validación y evaluación de un modelo.

La partición de Kaggle separa MUESTRAS nuevas, fotografiadas con CÁMARAS
nuevas (iPhone 14/16, mientras que entrenamiento es Samsung/Motorola) y de
SITIOS nuevos. La validación tiene que imitar eso:

  loso     Leave-One-Sample-Out: todas las fotos de una muestra salen juntas.
           Separar por foto sería una FUGA: fotos de la misma muestra son casi
           el mismo dato y el modelo solo tendría que "reconocer" la muestra.
  camara   LOSO + cámara cruzada: para la muestra s y cada cámara c con la que
           se fotografió, se entrena con fotos de las OTRAS muestras tomadas con
           OTRAS cámaras y se predicen las fotos de s tomadas con c. Imita el
           cambio de cámara de la prueba. Es la validación principal.
  letra    Se deja fuera a la vez todo un grupo de ids con la misma letra
           inicial (hipótesis: misma campaña/sitio). Imita "sitio nuevo".

Nivel de entrenamiento:
  muestra  un renglón por muestra (atributos promediados sobre sus fotos).
  foto     un renglón por foto con la curva de su muestra; la predicción de una
           muestra es el promedio de las predicciones de sus fotos.
"""
from __future__ import annotations

from typing import Callable, Iterator

import numpy as np
import pandas as pd

from .config import COLUMNAS
from .metrica import emd_por_muestra, proyectar_curvas


def particiones(fotos: pd.DataFrame, esquema: str) -> Iterator[tuple[np.ndarray, np.ndarray, str]]:
    """Genera (mascara_entrenamiento, mascara_prueba, clave) sobre las fotos."""
    sid, cam = fotos["sample_id"].values, fotos["camara"].values
    if esquema == "loso":
        for s in np.unique(sid):
            yield sid != s, sid == s, s
    elif esquema == "camara":
        for s in np.unique(sid):
            for c in np.unique(cam[sid == s]):
                tr = (sid != s) & (cam != c)
                if tr.sum() == 0:
                    continue
                yield tr, (sid == s) & (cam == c), f"{s}|{c}"
    elif esquema == "fotos":
        # INCORRECTO a propósito: 5 pliegues al azar sobre FOTOS. Fotos de la
        # misma muestra quedan a ambos lados -> fuga. Solo para demostrarla.
        rng = np.random.default_rng(0)
        pliegue = rng.permutation(len(fotos)) % 5
        for k in range(5):
            yield pliegue != k, pliegue == k, f"pliegue{k}"
    elif esquema == "letra":
        letra = fotos["grupo_letra"].values
        for l in np.unique(letra):
            yield letra != l, letra == l, l
    else:
        raise ValueError(esquema)


def _por_muestra(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df.groupby("sample_id", sort=True)[cols].mean()


def ajustar(fabrica: Callable, fotos_tr: pd.DataFrame, Y_muestra: pd.DataFrame,
            cols: list[str], nivel: str):
    """Entrena un modelo nuevo con las fotos dadas al nivel pedido."""
    if nivel == "muestra":
        X = _por_muestra(fotos_tr, cols)
        Y = Y_muestra.loc[X.index].values
        return fabrica().fit(X.values, Y, X.index.values)
    Y = Y_muestra.loc[fotos_tr["sample_id"]].values
    m = fabrica()
    extra = {}
    if getattr(m, "usa_reales", False) and "aug" in fotos_tr:
        # el ancla de extrapolación debe ver solo fotos reales: el desenfoque de las
        # copias aumentadas hace que la textura parezca más gruesa de lo que es
        extra["reales"] = ~fotos_tr["aug"].values.astype(bool)
    return m.fit(fotos_tr[cols].values, Y, fotos_tr["sample_id"].values, **extra)


def predecir(modelo, fotos_te: pd.DataFrame, cols: list[str], nivel: str) -> pd.DataFrame:
    """Curva predicha por muestra (índice = sample_id)."""
    if nivel == "muestra":
        X = _por_muestra(fotos_te, cols)
        return pd.DataFrame(modelo.predict(X.values), index=X.index, columns=COLUMNAS)
    P = pd.DataFrame(modelo.predict(fotos_te[cols].values), columns=COLUMNAS)
    P["sample_id"] = fotos_te["sample_id"].values
    P = P.groupby("sample_id", sort=True)[COLUMNAS].mean()
    return pd.DataFrame(proyectar_curvas(P.values), index=P.index, columns=COLUMNAS)


def evaluar(fabrica: Callable, fotos: pd.DataFrame, etiquetas: pd.DataFrame, cols: list[str],
            esquema: str = "camara", nivel: str = "muestra", post: Callable | None = None) -> dict:
    """Validación fuera-de-pliegue. Devuelve puntuación media, desviación y detalle.

    La puntuación es la EMD media por muestra (si una muestra se evalúa con
    varias cámaras, primero se promedia su EMD sobre ellas), igual que Kaggle
    promedia por muestra.
    """
    fotos = fotos[fotos["split"] == "train"].reset_index(drop=True)
    Y = etiquetas.set_index("sample_id")[COLUMNAS]
    filas, oof = [], []
    es_aug = fotos["aug"].values if "aug" in fotos else np.zeros(len(fotos), bool)
    for tr, te, clave in particiones(fotos, esquema):
        te = te & ~es_aug  # las copias aumentadas solo entrenan; nunca se evalúan
        if not te.any():
            continue
        m = ajustar(fabrica, fotos[tr], Y, cols, nivel)
        P = predecir(m, fotos[te], cols, nivel)
        if post is not None:  # corrección posterior que no se entrena (p. ej. estereología)
            P = post(P)
        e = emd_por_muestra(Y.loc[P.index].values, P.values)
        for s, v in zip(P.index, e):
            filas.append({"sample_id": s, "clave": clave, "emd": v})
        oof.append(P.assign(clave=clave))
    det = pd.DataFrame(filas)
    por_muestra = det.groupby("sample_id")["emd"].mean()
    return {
        "emd": float(por_muestra.mean()),
        "std": float(por_muestra.std(ddof=1)),
        "mediana": float(por_muestra.median()),
        "por_muestra": por_muestra,
        "detalle": det,
        "oof": pd.concat(oof),
    }
