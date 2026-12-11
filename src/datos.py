"""Carga de etiquetas, lista de fotos y resolución (px/mm) de cada foto.

Estructura de los datos de Kaggle (395 MB):
    Training_labels_updated.csv    24 curvas de entrenamiento (sample_id + 11 columnas)
    sample_submission.csv          ids de prueba en el formato de envío
    ppm_updated.csv                px/mm y especificaciones de cada cámara
    Training-All_Photos_updated/   ~127 fotos, nombre: <Camara>_<ID>_<n>.jpg
    Test_All_Photos/               fotos de prueba, nombre: <Camara>_HPC_<sitio> (n).JPG

Los nombres de carpeta traen a veces un nivel repetido (carpeta/carpeta/), por
eso aquí se buscan los archivos con glob recursivo en lugar de rutas fijas.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from .config import COLUMNAS, DATOS, PPM_RESPALDO

EXT_IMAGEN = {".jpg", ".jpeg", ".png"}
# Cámaras conocidas, de la más específica a la más general (el orden importa:
# "Motorola_Edge_60_fusion" debe probarse antes que "Motorola_Edge").
CAMARAS = sorted(PPM_RESPALDO, key=len, reverse=True)


def buscar(patron: str, raiz: Path = DATOS) -> Path:
    hits = sorted(Path(raiz).rglob(patron))
    if not hits:
        raise FileNotFoundError(
            f"No encontré '{patron}' dentro de {raiz}. ¿Corriste datos/descargar.py?"
        )
    return hits[0]


def normalizar(texto: str) -> str:
    """Minúsculas, sin acentos/diéresis y sin signos: 'HPC_Münster' -> 'hpcmunster'."""
    t = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    t = t.lower().replace("ue", "u")  # Muenster == Münster
    return re.sub(r"[^a-z0-9]", "", t)


# --- Etiquetas -----------------------------------------------------------------
def cargar_etiquetas(raiz: Path = DATOS) -> pd.DataFrame:
    ruta = buscar("Training_labels*.csv", raiz)
    df = pd.read_csv(ruta)
    df.columns = ["sample_id"] + COLUMNAS  # homogeniza nombres ("2.0" vs "2")
    df["sample_id"] = df["sample_id"].astype(str).str.strip()
    return df


def cargar_ids_prueba(raiz: Path = DATOS) -> pd.DataFrame:
    ruta = buscar("sample_submission.csv", raiz)
    df = pd.read_csv(ruta)
    df = df.rename(columns={df.columns[0]: "sample_id"})
    df["sample_id"] = df["sample_id"].astype(str).str.strip()
    return df


# --- Resolución de cada cámara -------------------------------------------------
def cargar_ppm(raiz: Path = DATOS) -> dict[str, tuple[float, int]]:
    """Devuelve {camara: (px_por_mm_nativo, lado_largo_nativo_px)}.

    No se conocen de antemano los nombres exactos de las columnas de
    ppm_updated.csv, así que se adivinan por palabras clave. Si algo falla se
    usa el respaldo de config.py y se avisa.
    """
    tabla = dict(PPM_RESPALDO)
    try:
        df = pd.read_csv(buscar("ppm*.csv", raiz))
        low = {c: c.lower() for c in df.columns}
        c_cam = next(c for c, l in low.items() if "cam" in l or "model" in l or "phone" in l)
        c_ppm = next(c for c, l in low.items() if "ppm" in l or ("px" in l and "mm" in l))
        c_res = [c for c, l in low.items() if c not in (c_cam, c_ppm)
                 and pd.api.types.is_numeric_dtype(df[c]) and df[c].max() > 1000]
        for _, r in df.iterrows():
            cam = emparejar_camara(str(r[c_cam])) or str(r[c_cam]).strip()
            lado = int(r[c_res].max()) if c_res else tabla.get(cam, (None, 4000))[1]
            tabla[cam] = (float(r[c_ppm]), lado)
    except (FileNotFoundError, StopIteration, KeyError, ValueError) as e:
        print(f"[aviso] uso px/mm de respaldo (config.PPM_RESPALDO): {e}")
    return tabla


def emparejar_camara(texto: str) -> str | None:
    n = normalizar(texto)
    for cam in CAMARAS:
        if n.startswith(normalizar(cam)) or normalizar(cam) == n:
            return cam
    return None


# --- Fotos ---------------------------------------------------------------------
def _carpeta(raiz: Path, palabra: str) -> Path:
    cands = [p for p in Path(raiz).rglob("*") if p.is_dir() and palabra.lower() in p.name.lower()]
    if not cands:
        raise FileNotFoundError(f"No hay carpeta con '{palabra}' en {raiz}")
    # la más profunda que contenga imágenes
    cands = [c for c in cands if any(f.suffix.lower() in EXT_IMAGEN for f in c.iterdir())]
    return max(cands, key=lambda p: len(p.parts))


def listar_fotos(split: str, ids: list[str], raiz: Path = DATOS) -> pd.DataFrame:
    """Tabla con una foto por renglón: ruta, cámara, sample_id, split.

    El sample_id se obtiene buscando, dentro del nombre normalizado del archivo,
    el id normalizado (se prueba primero el id más largo para no confundir
    'HPC_A' con 'HPC_AB'). Así funciona igual para F827 que para HPC_Audorfring.
    """
    carpeta = _carpeta(raiz, "train" if split == "train" else "test")
    ids_orden = sorted(ids, key=lambda s: len(normalizar(s)), reverse=True)
    filas, sin_id = [], []
    for f in sorted(carpeta.iterdir()):
        if f.suffix.lower() not in EXT_IMAGEN:
            continue
        cam = emparejar_camara(f.stem)
        resto = normalizar(f.stem)[len(normalizar(cam)):] if cam else normalizar(f.stem)
        sid = next((s for s in ids_orden if normalizar(s) and normalizar(s) in resto), None)
        if sid is None:
            sin_id.append(f.name)
            continue
        filas.append({"ruta": str(f), "archivo": f.name, "camara": cam or "desconocida",
                      "sample_id": sid, "split": split})
    if sin_id:
        print(f"[aviso] {len(sin_id)} fotos de {split} sin id reconocido, ej.: {sin_id[:3]}")
    df = pd.DataFrame(filas)
    faltan = set(ids) - set(df["sample_id"]) if len(df) else set(ids)
    if faltan:
        print(f"[aviso] {len(faltan)} ids de {split} sin ninguna foto: {sorted(faltan)[:5]}")
    return df


def ppm_efectivo(camara: str, lado_largo_px: int, tabla_ppm: dict) -> float:
    """px/mm real de una foto: el nativo de la cámara escalado por el tamaño.

    Las fotos de entrenamiento fueron reducidas por los organizadores (p. ej.
    Samsung 9248 px -> ~1600 px), así que su px/mm efectivo es mucho menor al
    de la tabla. Si no se corrige, el modelo aprende "qué teléfono" en vez de
    "qué suelo".
    """
    ppm_nat, lado_nat = tabla_ppm.get(camara, (np.nan, np.nan))
    return float(ppm_nat) * lado_largo_px / float(lado_nat)


def grupo_letra(sample_id: str) -> str:
    """Primera letra del id (F827 -> F). Hipótesis: identifica la campaña/sitio."""
    return str(sample_id)[0]
