"""Catálogo de experimentos (la "ruta de mejora") y bitácora experimentos.csv.

Cada experimento cambia UNA cosa respecto a uno anterior, para poder atribuirle
la mejora (o el empeoramiento). La bitácora guarda un renglón por experimento
con sus puntuaciones de validación; las columnas kaggle_public / kaggle_private
se llenan a mano después de enviar a Kaggle y NO se usan para elegir modelos.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import numpy as np
import pandas as pd

from .atributos import GRUPOS, columnas_de
from .config import BITACORA
from .modelos import (BusquedaInterna, CurvaConstante, Ensamble, KNNCurva, PLSCurva,
                      RidgeCurva, Uniforme)
from .validacion import ajustar, evaluar

ALPHAS = [0.3, 1, 3, 10, 30, 100, 300]
TODOS = GRUPOS
SIN_COLOR = tuple(g for g in GRUPOS if g != "color")
SIN_LBP = tuple(g for g in GRUPOS if g != "lbp")
SIN_LBP_NI_COLOR = tuple(g for g in GRUPOS if g not in ("lbp", "color"))


@dataclass
class Experimento:
    id: str
    descripcion: str
    fabrica: Callable
    grupos: tuple = TODOS
    nivel: str = "muestra"
    recorte: str = "charola"
    jpeg: int | None = None
    aug: tuple = ()  # tipos de aumentación (imagenes.TIPOS_AUMENTO) para copias de entrenamiento
    parches: int = 1  # cuadrícula n x n por foto; cada parche es un renglón (1 = foto completa)
    notas: str = ""
    extra: dict = field(default_factory=dict)


def _ridge_busqueda(objetivo):
    return lambda: BusquedaInterna(lambda alpha: RidgeCurva(alpha=alpha, objetivo=objetivo), ALPHAS)


def _pls_busqueda():
    return lambda: BusquedaInterna(lambda n_componentes: PLSCurva(n_componentes=n_componentes),
                                   [1, 2, 3, 4], nombre="n_componentes")


CATALOGO = [
    Experimento("E00", "Línea base trivial de Kaggle (curva uniforme)", Uniforme, grupos=()),
    Experimento("E01", "Curva media de entrenamiento (sin imagen)", lambda: CurvaConstante("media"), grupos=()),
    Experimento("E02", "Curva mediana de entrenamiento (óptima en L1)", lambda: CurvaConstante("mediana"), grupos=()),
    Experimento("E03", "kNN k=3 sobre todos los atributos", lambda: KNNCurva(k=3)),
    Experimento("E04", "Ridge PCA(3) alpha=10, solo textura por escala (dog+fft)",
                lambda: RidgeCurva(10, "pca"), grupos=("dog", "fft")),
    Experimento("E05", "Ridge PCA(3) alpha=10, todos los atributos", lambda: RidgeCurva(10, "pca")),
    Experimento("E06", "Ridge PCA(3), alpha por validación anidada", _ridge_busqueda("pca")),
    Experimento("E07", "Ridge sobre logit(curva), alpha por validación anidada", _ridge_busqueda("logit")),
    Experimento("E08", "PLS sobre logit(curva), nº componentes anidado", _pls_busqueda()),
    Experimento("E09", "E07 entrenando a nivel foto (más renglones)", _ridge_busqueda("logit"), nivel="foto"),
    Experimento("E10", "E07 sin atributos de color (robustez a cámara)", _ridge_busqueda("logit"), grupos=SIN_COLOR),
    Experimento("E11", "E07 recomprimiendo a JPEG q75 (armonizar compresión)", _ridge_busqueda("logit"), jpeg=75),
    Experimento("E12", "E07 con recorte central fijo en vez de detectar charola", _ridge_busqueda("logit"),
                recorte="centro"),
    Experimento("E13", "Ensamble: E07 + E08 + kNN", lambda: Ensamble(
        [_ridge_busqueda("logit")(), _pls_busqueda()(), KNNCurva(k=3)])),
    # --- Ronda de mejora: cada uno cambia UNA cosa respecto a E09 (el mejor modelo lineal) ---
    Experimento("E14", "E09 + copias con brillo distinto (0.8x / 1.2x)", _ridge_busqueda("logit"),
                nivel="foto", aug=("brillo",)),
    Experimento("E15", "E09 + copias rotadas 90/180/270 grados", _ridge_busqueda("logit"),
                nivel="foto", aug=("rotacion",)),
    Experimento("E16", "E09 + copias que simulan otra cámara (nitidez, ruido, color)", _ridge_busqueda("logit"),
                nivel="foto", aug=("camara",)),
    Experimento("E17", "E09 + las tres aumentaciones juntas", _ridge_busqueda("logit"),
                nivel="foto", aug=("brillo", "rotacion", "camara")),
    Experimento("E18", "E09 sin atributos de color", _ridge_busqueda("logit"),
                nivel="foto", grupos=SIN_COLOR),
    # --- Variantes de E16 (la mejor): cada una cambia una cosa respecto a E16 ---
    Experimento("E19", "E16 con 4 copias de cámara por foto (en vez de 1)", _ridge_busqueda("logit"),
                nivel="foto", aug=("camara", "camara1", "camara2", "camara3")),
    Experimento("E20", "E16 solo con la parte de nitidez (sin color ni ruido)", _ridge_busqueda("logit"),
                nivel="foto", aug=("nitidez",)),
    Experimento("E21", "E16 solo con la parte de color y ruido (sin nitidez)", _ridge_busqueda("logit"),
                nivel="foto", aug=("color",)),
    Experimento("E22", "E16 con cambios más fuertes (más desenfoque, ruido y color)", _ridge_busqueda("logit"),
                nivel="foto", aug=("fuerte",)),
    # --- Entrenar por parches: más renglones por muestra ---
    Experimento("E23", "E09 por parches 2x2 (cada foto = 4 renglones)", _ridge_busqueda("logit"),
                nivel="foto", parches=2),
    Experimento("E24", "E16 por parches 2x2 (parches + copia de cámara)", _ridge_busqueda("logit"),
                nivel="foto", aug=("camara",), parches=2),
    Experimento("E25", "E09 por parches 3x3 (cada foto = 9 renglones)", _ridge_busqueda("logit"),
                nivel="foto", parches=3),
    # --- Quitar los grupos que más "delatan" la cámara (diagnóstico de prueba: lbp y color
    #     son los más desplazados entre entrenamiento y prueba) ---
    Experimento("E26", "E16 sin atributos LBP (microtextura sensible a la cámara)", _ridge_busqueda("logit"),
                nivel="foto", aug=("camara",), grupos=SIN_LBP),
    Experimento("E27", "E16 sin LBP ni color", _ridge_busqueda("logit"),
                nivel="foto", aug=("camara",), grupos=SIN_LBP_NI_COLOR),
]
POR_ID = {e.id: e for e in CATALOGO}

COLUMNAS_BITACORA = ["id", "fecha", "descripcion", "grupos", "nivel", "recorte", "jpeg", "aug", "parches", "n_atributos",
                     "hiperparametros", "cv_loso", "cv_loso_std", "cv_camara", "cv_camara_std",
                     "cv_letra", "segundos", "kaggle_public", "kaggle_private", "notas"]


def leer_bitacora() -> pd.DataFrame:
    if BITACORA.exists() and BITACORA.stat().st_size > 0:
        return pd.read_csv(BITACORA, dtype={"id": str})
    return pd.DataFrame(columns=COLUMNAS_BITACORA)


def registrar(fila: dict) -> pd.DataFrame:
    """Agrega o reemplaza el renglón del experimento conservando lo que se
    haya escrito a mano en kaggle_public / kaggle_private / notas."""
    bit = leer_bitacora()
    previa = bit[bit["id"] == fila["id"]]
    if len(previa):
        for c in ("kaggle_public", "kaggle_private"):
            if pd.notna(previa.iloc[0].get(c)):
                fila[c] = previa.iloc[0][c]
        bit = bit[bit["id"] != fila["id"]]
    bit = pd.concat([bit, pd.DataFrame([fila])], ignore_index=True)
    bit = bit.reindex(columns=COLUMNAS_BITACORA).sort_values("id")
    bit.to_csv(BITACORA, index=False)
    return bit


def correr(exp: Experimento, fotos_att: pd.DataFrame, etiquetas: pd.DataFrame,
           esquemas=("loso", "camara", "letra"), guardar=True) -> dict:
    """Evalúa un experimento con los esquemas pedidos y lo anota en la bitácora."""
    t0 = time.time()
    cols = columnas_de(fotos_att.columns, exp.grupos) if exp.grupos else ["ppm"]
    res = {e: evaluar(exp.fabrica, fotos_att, etiquetas, cols, e, exp.nivel) for e in esquemas}
    # hiperparámetro elegido al entrenar con TODO el entrenamiento
    final = ajustar(exp.fabrica, fotos_att[fotos_att.split == "train"],
                    etiquetas.set_index("sample_id"), cols, exp.nivel)
    hp = _hiperparametros(final)
    fila = {
        "id": exp.id, "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "descripcion": exp.descripcion, "grupos": "+".join(exp.grupos) or "-",
        "nivel": exp.nivel, "recorte": exp.recorte, "jpeg": exp.jpeg or "",
        "aug": "+".join(exp.aug), "parches": exp.parches,
        "n_atributos": len(cols) if exp.grupos else 0, "hiperparametros": hp,
        "segundos": round(time.time() - t0, 1), "notas": exp.notas,
    }
    for e, r in res.items():
        fila[f"cv_{e}"] = round(r["emd"], 3)
        if f"cv_{e}_std" in COLUMNAS_BITACORA:
            fila[f"cv_{e}_std"] = round(r["std"], 3)
    if guardar:
        registrar(fila)
    return {"fila": fila, "resultados": res, "modelo_final": final, "cols": cols}


def _hiperparametros(m) -> str:
    if isinstance(m, BusquedaInterna):
        return f"{m.nombre}={m.mejor_}"
    if isinstance(m, Ensamble):
        return "; ".join(_hiperparametros(x) for x in m.ajustados_)
    if isinstance(m, RidgeCurva):
        return f"alpha={m.alpha}"
    if isinstance(m, KNNCurva):
        return f"k={m.k}"
    return "-"


def mejor_experimento(columna: str = "cv_camara") -> str:
    """Id del experimento con menor error de validación (NUNCA del leaderboard)."""
    bit = leer_bitacora().dropna(subset=[columna])
    if bit.empty:
        raise RuntimeError("La bitácora está vacía: corre primero los experimentos.")
    return str(bit.loc[bit[columna].astype(float).idxmin(), "id"])
