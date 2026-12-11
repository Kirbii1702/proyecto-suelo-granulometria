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

from functools import lru_cache

from .atributos import GRUPOS, calcular_atributos, columnas_de
from .config import BITACORA
from .modelos import (BusquedaInterna, ConAncla, CurvaConstante, Ensamble, KNNCurva, PLSCurva,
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
    estereo: tuple = ()        # columnas donde se mezcla la curva estereológica (estereologia.py)
    peso_estereo: float = 0.5  # peso de la estereología en esas columnas
    finos_arena: float | str | None = None  # % < 0.063 mm en arenas limpias; "etiquetas" = mediana de las de entrenamiento
    forma_arena: bool = False         # en arenas, 0.2 mm interpolado en log(d) entre 0.063 y 0.63 mm
    calibrado_9px: bool = False       # usar también la estereología a ~9 px, corregida con una recta
    extrapolar_9px: bool = False      # antes de la recta, extrapolar a resolución infinita (3 resoluciones)
    solo_tamiz: bool = False          # prueba: 0 bajo 0.063 mm (sus etiquetas solo se tamizaron)
    cola_medida: bool = False         # arenas: 6.3 y 20 mm de la estereología, 63 mm = 100
    notas: str = ""
    extra: dict = field(default_factory=dict)


def _ridge_busqueda(objetivo):
    return lambda: BusquedaInterna(lambda alpha: RidgeCurva(alpha=alpha, objetivo=objetivo), ALPHAS)


@lru_cache(maxsize=None)  # se llama en cada pliegue; la respuesta no cambia
def _indice(columna: str, grupos=TODOS) -> int:
    """Posición de un atributo dentro de las columnas de un experimento.

    Los modelos reciben matrices sin nombres, así que el ancla necesita saber en
    qué columna está su atributo. Se calcula con una imagen de ruido, porque el
    orden de las columnas es el orden en que calcular_atributos las produce.
    """
    rng = np.random.default_rng(0)
    claves = calcular_atributos(rng.integers(0, 255, (400, 400, 3), dtype=np.uint8), grupos).keys()
    return columnas_de(list(claves), grupos).index(columna)


def _con_ancla(grupos=TODOS):
    """E16 + ancla de extrapolación con el centro de escala de la textura (DoG)."""
    def fabrica():
        return ConAncla(_ridge_busqueda("logit")(), idx=_indice("dog_centro_log2mm", grupos))
    return fabrica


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
    # --- Correcciones físicas (libreta de Sadam Torres): suelos fuera del rango de entrenamiento ---
    Experimento("E28", "E16 + ancla de extrapolación (1 atributo de escala) para suelos más gruesos",
                _con_ancla(), nivel="foto", aug=("camara",)),
    Experimento("E29", "E28 + estereología de granos mezclada 50/50 en 6.3 y 20 mm",
                _con_ancla(), nivel="foto", aug=("camara",), estereo=("6.3", "20")),
    # 2 mm solo se mezcla donde mide >= 25 px (fotos de prueba a 14 px/mm), la misma
    # resolución a la que la estereología se validó en entrenamiento (6.3 mm a 4.5 px/mm)
    Experimento("E30", "E29 + estereología también en 2 mm (solo donde 2 mm mide >= 25 px)",
                _con_ancla(), nivel="foto", aug=("camara",), estereo=("2", "6.3", "20")),
    Experimento("E31", "E30 + supuesto de arena limpia: 5 % de finos si la estereología ve arena",
                _con_ancla(), nivel="foto", aug=("camara",), estereo=("2", "6.3", "20"), finos_arena=5.0,
                notas="supuesto físico no validable con entrenamiento"),
    Experimento("E32", "E31 + en arenas, 0.2 mm interpolado en log(d) entre 0.063 y 0.63 mm",
                _con_ancla(), nivel="foto", aug=("camara",), estereo=("2", "6.3", "20"), finos_arena=5.0,
                forma_arena=True, notas="comprobado solo con H616 (50.3 vs 47.7 real)"),
    # En entrenamiento 2 mm mide ~9 px; en prueba 0.63 mm mide ~9 px. La recta que corrige
    # el sesgo se aprende en entrenamiento (2 mm) y se aplica en prueba (0.63 mm).
    Experimento("E33", "E32 + estereología a ~9 px calibrada con una recta (0.63 mm en prueba)",
                _con_ancla(), nivel="foto", aug=("camara",), estereo=("2", "6.3", "20"), finos_arena=5.0,
                forma_arena=True, calibrado_9px=True),
    Experimento("E34", "E33 + la estereología a ~9 px se extrapola a resolución infinita antes de la recta",
                _con_ancla(), nivel="foto", aug=("camara",), estereo=("2", "6.3", "20"), finos_arena=5.0,
                forma_arena=True, calibrado_9px=True, extrapolar_9px=True),
    Experimento("E35", "E33 con peso 1.0 a la estereología (en vez de 0.5): usar solo la medición donde existe",
                _con_ancla(), nivel="foto", aug=("camara",), estereo=("2", "6.3", "20"), peso_estereo=1.0,
                finos_arena=5.0, forma_arena=True, calibrado_9px=True,
                notas="barrido 0.25/0.5/0.75/1.0: camara 40.17/40.06/40.26/40.58 (empate); letra 72.9/69.4/66.2/63.3"),
    Experimento("E36", "E33 + 0 bajo 0.063 mm en prueba (sus etiquetas solo se tamizaron)",
                _con_ancla(), nivel="foto", aug=("camara",), estereo=("2", "6.3", "20"), finos_arena=5.0,
                forma_arena=True, calibrado_9px=True, solo_tamiz=True,
                notas="dato de cómo se midió la etiqueta de prueba; no cambia la validación"),
    Experimento("E37", "E36 con los finos de arena limpia tomados de las etiquetas (H616) en vez de 5 %",
                _con_ancla(), nivel="foto", aug=("camara",), estereo=("2", "6.3", "20"), finos_arena="etiquetas",
                forma_arena=True, calibrado_9px=True, solo_tamiz=True,
                notas="supuesto físico; el valor sale de la única arena limpia de entrenamiento"),
    Experimento("E38", "E37 + en arenas, 6.3 y 20 mm solo de la estereología y 63 mm = 100",
                _con_ancla(), nivel="foto", aug=("camara",), estereo=("2", "6.3", "20"), finos_arena="etiquetas",
                forma_arena=True, calibrado_9px=True, solo_tamiz=True, cola_medida=True,
                notas="en entrenamiento ninguna muestra se ve como arena: no cambia la validación"),
]
POR_ID = {e.id: e for e in CATALOGO}

COLUMNAS_BITACORA = ["id", "fecha", "descripcion", "grupos", "nivel", "recorte", "jpeg", "aug", "parches", "estereo", "n_atributos",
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
    post = posproceso(exp, fotos_att[fotos_att.split == "train"])
    res = {e: evaluar(exp.fabrica, fotos_att, etiquetas, cols, e, exp.nivel, post) for e in esquemas}
    # hiperparámetro elegido al entrenar con TODO el entrenamiento
    final = ajustar(exp.fabrica, fotos_att[fotos_att.split == "train"],
                    etiquetas.set_index("sample_id"), cols, exp.nivel)
    hp = _hiperparametros(final)
    fila = {
        "id": exp.id, "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "descripcion": exp.descripcion, "grupos": "+".join(exp.grupos) or "-",
        "nivel": exp.nivel, "recorte": exp.recorte, "jpeg": exp.jpeg or "",
        "aug": "+".join(exp.aug), "parches": exp.parches,
        "estereo": (f"{'+'.join(exp.estereo)} ({exp.peso_estereo})" if exp.estereo else "")
                   + (f"; finos arena {exp.finos_arena}%" if exp.finos_arena is not None else "")
                   + ("; forma arena" if exp.forma_arena else "")
                   + ("; cola medida" if exp.cola_medida else "")
                   + ("; solo tamiz" if exp.solo_tamiz else "")
                   + ("; calibrado 9px" if exp.calibrado_9px else "")
                   + (" extrapolado" if exp.extrapolar_9px else ""),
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


def posproceso(exp: Experimento, fotos: pd.DataFrame, fotos_tr: pd.DataFrame | None = None):
    """Corrección que se aplica a las curvas ya predichas (None si el experimento no tiene).

    La estereología no se entrena: se mide en las fotos de las mismas muestras que
    se predicen, así que en validación no hay fuga. La calibración a ~9 px sí usa
    etiquetas: se ajusta con `fotos_tr` dejando fuera la muestra que se corrige.
    """
    if not exp.estereo:
        return None
    from . import datos
    from .estereologia import (cola_medida_en_arenas, corregir_9px, finos_de_arena, finos_de_arenas_limpias,
                               forma_de_arena, mezclar, por_muestra, solo_tamiz)
    S = por_muestra(fotos)
    fotos_tr = fotos if fotos_tr is None else fotos_tr
    etiquetas = datos.cargar_etiquetas().set_index("sample_id")
    finos = finos_de_arenas_limpias(etiquetas) if exp.finos_arena == "etiquetas" else exp.finos_arena

    def post(P):
        P = mezclar(P, S, exp.estereo, exp.peso_estereo)
        if exp.calibrado_9px:
            P = corregir_9px(P, fotos, fotos_tr, etiquetas, exp.peso_estereo, exp.extrapolar_9px)
        if finos is not None:
            P = finos_de_arena(P, S, finos)
        if exp.forma_arena:
            P = forma_de_arena(P, S)
        if exp.cola_medida:
            P = cola_medida_en_arenas(P, S)
        if exp.solo_tamiz:
            P = solo_tamiz(P, etiquetas)
        return P
    return post


def _hiperparametros(m) -> str:
    if isinstance(m, ConAncla):
        return f"{_hiperparametros(m.base_)}; ancho={m.ancho}"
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
