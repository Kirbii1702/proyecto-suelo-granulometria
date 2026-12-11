"""Estereología de granos: medir la curva directamente en la foto, sin entrenar.

Idea (principio de Delesse): en un corte plano, la fracción de ÁREA que ocupan
los granos de cierto tamaño es igual a su fracción de VOLUMEN (y de masa, si la
densidad es la misma). Así que si se segmentan los granos visibles y se mide su
diámetro equivalente, el % del área en granos menores que d estima el % de masa
que pasa por d.

Límite físico: solo se ven granos de unos cuantos píxeles para arriba. Las fotos
de entrenamiento tienen ~4.5 px/mm (granos ≥ ~1 mm); las de prueba tienen 14–20
px/mm (granos ≥ ~0.25 mm). Por eso la curva estereológica solo tiene valores en
los diámetros que la resolución permite (el resto queda en NaN).

Adaptado de la libreta pública de Sadam Torres
(https://www.kaggle.com/code/sadamtorres/soil-psd-physics-not-deep-learning):
segmentación por cuencas (watershed) en varias escalas, de granos gruesos a finos.
"""
from __future__ import annotations

import hashlib
import os
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import regionprops
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

from .config import CACHE, COLUMNAS, SOPORTE
from .imagenes import leer_rgb, recortar_charola, reescalar

ESCALAS_MM = (8, 2.5, 0.8, 0.25)  # tamaños mínimos de grano que se buscan, de grueso a fino
PX_MIN = 3.0                      # una escala se usa solo si su grano mínimo mide >= 3 px
FACTOR_FORMA = 0.9                # diámetro de tamiz ≈ 0.9 × diámetro equivalente en área
PX_VALIDOS = 25                   # un diámetro se usa solo si mide >= 25 px (ver por_muestra)


def _gris_normalizado(img, ppm, sigma_mm=20):
    """Gris dividido entre su versión muy suavizada: quita sombras e iluminación desigual."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return g / (cv2.GaussianBlur(g, (0, 0), sigma_mm * ppm / 4) + 1e-3)


def segmentar_granos(img, ppm, dmin_mm, contraste_min, solidez_min):
    """Granos de diámetro >= dmin_mm como etiquetas enteras (0 = fondo), o None.

    1. Un grano es más claro que su entorno: umbral contra el promedio local.
    2. La distancia al borde tiene un máximo en el centro de cada grano: esos
       máximos son las semillas del watershed, que separa granos que se tocan.
    3. Se descartan regiones poco convexas (solidez baja) o con poco contraste.
    """
    gn = _gris_normalizado(img, ppm)
    gs = cv2.GaussianBlur(gn, (0, 0), max(0.3 * dmin_mm * ppm / 2, 0.6))
    local = cv2.GaussianBlur(gs, (0, 0), 2 * dmin_mm * ppm)
    rmin = max(dmin_mm * ppm / 2, 1.0)
    claro = ndi.binary_opening(gs > local, iterations=max(1, int(rmin / 2)))
    dist = ndi.distance_transform_edt(claro)
    semillas, n = ndi.label(h_maxima(dist, max(0.5 * rmin, 0.5)) & (dist >= rmin))
    if n == 0:
        return None
    etq = watershed(-dist, semillas, mask=claro)
    ids = np.arange(1, n + 1)
    # contraste = brillo medio del grano - brillo del anillo que lo rodea
    dil = ndi.grey_dilation(etq, size=5)
    anillo = (etq == 0) & (dil > 0)
    contraste = ndi.mean(gs, etq, ids) - np.nan_to_num(ndi.mean(np.where(anillo, gs, np.nan), dil, ids), nan=1.0)
    ok = np.zeros(n + 1, bool)
    for rp in regionprops(etq):
        d = 2 * np.sqrt(rp.area / np.pi) / ppm
        ok[rp.label] = rp.solidity >= solidez_min and contraste[rp.label - 1] >= contraste_min and d >= dmin_mm
    return np.where(ok[etq], etq, 0)


def _energia_fina(img, ppm, escala_mm):
    """Cuánta textura fina hay alrededor de cada píxel (para reconocer arena que
    se hace pasar por un grano grande liso: un grano real es liso por dentro)."""
    gn = _gris_normalizado(img, ppm)
    hf = gn - cv2.GaussianBlur(gn, (0, 0), max(escala_mm * ppm / 4, 0.6))
    return cv2.GaussianBlur(hf * hf, (0, 0), max(escala_mm * ppm / 2, 1.0)) ** 0.5


def granos_multiescala(img, ppm, escalas=ESCALAS_MM, razon_hf=0.6):
    """Busca granos de la escala más gruesa a la más fina, cada vez solo en el área libre.

    Devuelve (diámetros_mm, áreas_px, fracción_de_matriz). La matriz es el área lisa
    y lejana a cualquier grano: suelo más fino que la resolución.
    """
    H, W = img.shape[:2]
    libre = np.ones((H, W), bool)
    aceptados = np.zeros((H, W), bool)
    granos = []
    for k, dmin in enumerate(escalas):
        grueso = dmin >= 0.8
        etq = segmentar_granos(img, ppm, dmin, 0.10 if grueso else 0.05, 0.82 if grueso else 0.6)
        if etq is None:
            continue
        ids = np.unique(etq)
        ids = ids[ids > 0]
        if len(ids) == 0:
            continue
        hf = _energia_fina(img, ppm, dmin / 4)
        area = ndi.sum(np.ones_like(etq), etq, ids)
        area_libre = ndi.sum(libre.astype(np.uint8), etq, ids)
        hf_dentro = ndi.mean(hf, etq, ids)
        dil = ndi.grey_dilation(etq, size=int(max(3, 0.5 * dmin * ppm)) | 1)
        anillo = (etq == 0) & (dil > 0)
        hf_fuera = np.nan_to_num(ndi.mean(np.where(anillo, hf, np.nan), dil, ids), nan=np.inf)
        dmax = escalas[k - 1] * 2.5 if k else np.inf  # lo más grande ya lo buscó la escala anterior
        for j, i in enumerate(ids):
            if area_libre[j] < 0.8 * area[j]:
                continue  # se encima con un grano ya aceptado
            d = 2 * np.sqrt(area[j] / np.pi) / ppm
            if not dmin <= d <= dmax:
                continue
            if k < len(escalas) - 1 and hf_dentro[j] > razon_hf * hf_fuera[j]:
                continue  # textura fina por dentro: es un parche de arena, no un grano
            m = etq == i
            granos.append((d, area[j]))
            aceptados |= m
            libre &= ~ndi.binary_dilation(m, iterations=2)
    granos = np.array(granos).reshape(-1, 2)
    hf = _energia_fina(img, ppm, escalas[-1])
    cerca = ndi.binary_dilation(aceptados, iterations=int(max(2, 1.5 * escalas[-1] * ppm)))
    liso = hf < np.percentile(hf[aceptados], 30) if aceptados.any() else np.ones_like(libre)
    return granos[:, 0], granos[:, 1], float((libre & ~cerca & liso).mean())


def curva_estereologica(diam, area, matriz, dmin_mm):
    """% que pasa en cada diámetro de SOPORTE >= dmin_mm (NaN en los menores)."""
    d = diam * FACTOR_FORMA
    tot = area.sum()
    cum = np.full(len(SOPORTE), np.nan)
    for k, s in enumerate(SOPORTE):
        if s >= dmin_mm:
            frac = area[d < s].sum() / tot if tot > 0 else 1.0
            cum[k] = 100 * (matriz + (1 - matriz) * frac)
    cum[-1] = 100
    return cum


def _una_foto(args):
    """Curva estereológica media de una foto, sobre varias teselas cuadradas."""
    ruta, ppm_foto, ppm_obj, tesela_mm, n_teselas = args
    img = recortar_charola(leer_rgb(ruta))
    ppm = ppm_foto
    if ppm_obj < ppm_foto:  # nunca se aumenta la resolución: no crea información
        img, ppm = reescalar(img, ppm_foto, ppm_obj), ppm_obj
    escalas = tuple(e for e in ESCALAS_MM if e * ppm >= PX_MIN)
    H, W = img.shape[:2]
    T = int(tesela_mm * ppm)
    ys = np.linspace(0, max(H - T, 0), max(1, H // T)).astype(int)
    xs = np.linspace(0, max(W - T, 0), max(1, W // T)).astype(int)
    curvas = []
    for y, x in [(y, x) for y in ys for x in xs][:n_teselas]:
        d, a, m = granos_multiescala(img[y:y + T, x:x + T], ppm, escalas)
        curvas.append(curva_estereologica(d, a, m, escalas[-1]))
    return np.nanmean(np.array(curvas), axis=0), ppm, escalas[-1]


def por_muestra(fotos: pd.DataFrame, px_validos: float = PX_VALIDOS) -> pd.DataFrame:
    """Curva estereológica media por muestra (índice sample_id, columnas COLUMNAS).

    Un valor en el diámetro d solo se conserva si d mide al menos `px_validos`
    píxeles en la foto. Es la resolución a la que sí se pudo validar contra las
    etiquetas de entrenamiento (6.3 mm a ~4.5 px/mm ≈ 28 px: error medio 6.8
    puntos). A ~9 px (2 mm en entrenamiento) el error sube a 19 puntos, así que
    no se confía en diámetros tan mal resueltos.
    """
    st = estereologia(fotos).copy()
    for c, d in zip(COLUMNAS, SOPORTE):
        st.loc[d * st["ppm_trabajo"] < px_validos, f"st_{c}"] = np.nan
    S = st.groupby("sample_id")[[f"st_{c}" for c in COLUMNAS]].mean()
    S.columns = COLUMNAS
    return S


def mezclar(P: pd.DataFrame, S: pd.DataFrame, columnas, peso: float) -> pd.DataFrame:
    """En las `columnas` pedidas: (1 - peso) * modelo + peso * estereología.

    Solo se mezcla donde la estereología tiene valor (la resolución alcanza);
    después se proyecta a una curva válida.
    """
    from .metrica import proyectar_curvas
    P = P.copy()
    for c in columnas:
        s = S.reindex(P.index)[c]
        ok = s.notna().values
        P.loc[ok, c] = (1 - peso) * P.loc[ok, c] + peso * s[ok]
    return pd.DataFrame(proyectar_curvas(P.values), index=P.index, columns=P.columns)


PX_CALIBRADO = (7, 12)  # rango de px por diámetro donde se usa la calibración (~9 px)


FACTORES_RES = (1.0, 0.93, 0.86)  # resoluciones para extrapolar: base, -7 %, -14 %


def _ppm_base(fotos: pd.DataFrame) -> float:
    """Resolución de trabajo: ~4.5 px/mm en entrenamiento (fotos reducidas), 14 en prueba."""
    return 4.5 if (fotos["split"] == "train").all() else 14.0


def _a_9px(fotos: pd.DataFrame, extrapolar: bool = False) -> pd.DataFrame:
    """Valor estereológico por muestra en los diámetros que miden ~9 px en la foto.

    A esa resolución la estereología está sesgada (los granos se ven más grandes
    de lo que son), pero el sesgo es parecido en cualquier foto con la misma
    cantidad de px por diámetro. Columnas: (diámetro, valor) en formato largo.

    Con `extrapolar=True` (E34) la medición se repite a tres resoluciones
    (FACTORES_RES) y se extrapola en línea recta en h = 1/ppm hasta h = 0, es
    decir, a "resolución infinita". Los factores son tan cercanos a 1 porque la
    escala de grano más fina tiene que seguir midiendo >= 3 px (0.25 mm a
    >= 12 px/mm en prueba; 0.8 mm a >= 3.75 px/mm en entrenamiento).
    """
    if not extrapolar:
        return _medir_9px(estereologia(fotos))
    base = _ppm_base(fotos)
    medidas = []
    for f in FACTORES_RES:
        L = _medir_9px(estereologia(fotos, ppm_obj=base * f), ppm_ref=base)
        medidas.append(L.assign(h=1 / (base * f)))
    M = pd.concat(medidas)
    filas = []
    for (s, c), g in M.dropna(subset=["st"]).groupby(["sample_id", "columna"]):
        if len(g) >= 2:
            b, a = np.polyfit(g.h.values, g.st.values, 1)
            filas.append({"sample_id": s, "columna": c, "st": float(np.clip(a, 0, 100))})
    return pd.DataFrame(filas, columns=["sample_id", "columna", "st"])


def _medir_9px(st: pd.DataFrame, ppm_ref: float | None = None) -> pd.DataFrame:
    """Elige, por foto, el diámetro que mide ~9 px. Si se da `ppm_ref`, el diámetro
    se elige con esa resolución (la base), para que las tres mediciones de la
    extrapolación sean del mismo diámetro aunque la resolución cambie."""
    filas = []
    for c, d in zip(COLUMNAS, SOPORTE):
        px = d * (st["ppm_trabajo"] if ppm_ref is None else pd.Series(ppm_ref, index=st.index))
        m = (px >= PX_CALIBRADO[0]) & (px <= PX_CALIBRADO[1])
        if m.any():
            v = st[m].groupby("sample_id")[f"st_{c}"].mean()
            filas.append(pd.DataFrame({"sample_id": v.index, "columna": c, "st": v.values}))
    return pd.concat(filas, ignore_index=True) if filas else pd.DataFrame(columns=["sample_id", "columna", "st"])


def calibracion_9px(fotos_tr: pd.DataFrame, etiquetas: pd.DataFrame, excluir=None, extrapolar=False):
    """Recta real = a + b * estereología a ~9 px, ajustada con las etiquetas de entrenamiento.

    En entrenamiento el diámetro que mide ~9 px es 2 mm (a ~4.5 px/mm); en prueba
    es 0.63 mm (a 14 px/mm). `excluir` quita una muestra del ajuste (para que la
    validación no use la etiqueta de la muestra que se corrige).
    """
    L = _a_9px(fotos_tr, extrapolar)
    if excluir is not None:
        L = L[L.sample_id != excluir]
    y = [etiquetas.loc[s, c] for s, c in zip(L.sample_id, L.columna)]
    b, a = np.polyfit(L.st.values, np.asarray(y, float), 1)
    return a, b


def corregir_9px(P: pd.DataFrame, fotos: pd.DataFrame, fotos_tr: pd.DataFrame,
                 etiquetas: pd.DataFrame, peso: float = 0.5, extrapolar: bool = False) -> pd.DataFrame:
    """Mezcla en P la estereología calibrada de los diámetros que miden ~9 px.

    Si las muestras de P son de entrenamiento, la recta se ajusta sin cada una
    (dejar-una-fuera); si son de prueba, con todo el entrenamiento. Con
    `extrapolar=True` la recta se aplica al valor extrapolado a resolución infinita.
    """
    from .metrica import proyectar_curvas
    P = P.copy()
    L = _a_9px(fotos, extrapolar)
    cal_total = calibracion_9px(fotos_tr, etiquetas, extrapolar=extrapolar)
    for s, c, v in zip(L.sample_id, L.columna, L.st):
        if s not in P.index:
            continue
        a, b = (calibracion_9px(fotos_tr, etiquetas, excluir=s, extrapolar=extrapolar)
                if s in etiquetas.index else cal_total)
        P.loc[s, c] = (1 - peso) * P.loc[s, c] + peso * float(np.clip(a + b * v, 0, 100))
    return pd.DataFrame(proyectar_curvas(P.values), index=P.index, columns=P.columns)


def es_arena(P: pd.DataFrame, S: pd.DataFrame, umbral_2mm: float = 85) -> np.ndarray:
    """True donde la estereología (con buena resolución) ve >= umbral_2mm % bajo 2 mm."""
    return (S.reindex(P.index)["2"] >= umbral_2mm).values


def forma_de_arena(P: pd.DataFrame, S: pd.DataFrame) -> pd.DataFrame:
    """En las arenas, el punto de 0.2 mm se interpola en log(d) entre 0.063 y 0.63 mm.

    Por qué: después de bajar los finos a 5 %, el modelo dejaba casi toda la
    arena entre 0.063 y 0.2 mm (5 % -> ~55 %), una forma rara en arenas
    naturales. La interpolación logarítmica es la que se usa en laboratorio.
    Comprobada con las etiquetas reales de la única arena limpia de
    entrenamiento, H616: da 50.3 % contra 47.7 % real. En los suelos limosos
    falla más (error medio 8.2 en las 11 muestras finas), por eso solo se aplica
    a las arenas. Idea de la libreta de Sadam Torres.
    """
    from .metrica import proyectar_curvas
    P = P.copy()
    w = np.log(0.2 / 0.063) / np.log(0.63 / 0.063)  # posición de 0.2 mm en el eje log: ~0.50
    a = es_arena(P, S)
    P.loc[a, "0.2"] = P.loc[a, "0.063"] + (P.loc[a, "0.63"] - P.loc[a, "0.063"]) * w
    return pd.DataFrame(proyectar_curvas(P.values), index=P.index, columns=P.columns)


def finos_de_arena(P: pd.DataFrame, S: pd.DataFrame, finos: float, umbral_2mm: float = 85) -> pd.DataFrame:
    """Supuesto de "arena limpia": pocos finos en las muestras que se ven como arena.

    Por qué: de las 11 muestras finas de entrenamiento, 10 son limosas; solo H616
    es arena limpia (2.8 % < 0.063 mm). Así que el modelo aprendió "si es fino,
    tiene 20–50 % de limo" y se lo asigna también a una arena. Eso no se puede
    corregir con estos datos; es un supuesto físico, tomado de la libreta de
    Sadam Torres (5 %), y NO está validado.

    "Arena" = la estereología, medida con buena resolución, ve >= umbral_2mm % del
    suelo por debajo de 2 mm. En entrenamiento nunca se cumple (2 mm mide ~9 px),
    así que la validación no cambia.
    """
    from .metrica import proyectar_curvas
    P = P.copy()
    arena = es_arena(P, S, umbral_2mm)
    i063 = COLUMNAS.index("0.063")
    for k in np.where(arena)[0]:
        actual = P.iloc[k, i063]
        if actual > finos:  # se escala todo lo fino para conservar la forma de la curva
            P.iloc[k, :i063 + 1] *= finos / actual
    return pd.DataFrame(proyectar_curvas(P.values), index=P.index, columns=P.columns)


def finos_de_arenas_limpias(etiquetas: pd.DataFrame) -> float:
    """Nivel de finos de una arena limpia, tomado de las etiquetas de entrenamiento (E37).

    Arena limpia = >= 85 % bajo 2 mm y <= 10 % bajo 0.063 mm. Solo H616 cumple
    (2.8 %). Así el valor sale de los datos y no de una elección a mano (el 5 %).
    """
    limpias = etiquetas[(etiquetas["2"] >= 85) & (etiquetas["0.063"] <= 10)]
    return float(limpias["0.063"].median())


def cola_medida_en_arenas(P: pd.DataFrame, S: pd.DataFrame) -> pd.DataFrame:
    """En las arenas, 6.3 y 20 mm salen solo de la estereología y 63 mm es 100 % (E38).

    Por qué: el regresor le da a toda arena un 2–4 % de material mayor a 6.3 mm.
    En las fotos de prueba un grano de 6.3 mm mide ~90 px: si existiera se vería,
    y la estereología no lo encuentra. Es la resolución a la que sí se validó la
    estereología (error 6.8 en 6.3 mm y 6.4 en 20 mm). Idea de la libreta de
    Sadam Torres, versión 6.
    """
    from .metrica import proyectar_curvas
    P = P.copy()
    a = es_arena(P, S)
    for c in ("6.3", "20"):
        s = S.reindex(P.index)[c]
        ok = a & s.notna().values
        P.loc[ok, c] = s[ok]
    P.loc[a, "63"] = 100.0
    return pd.DataFrame(proyectar_curvas(P.values), index=P.index, columns=P.columns)


def solo_tamiz(P: pd.DataFrame, etiquetas: pd.DataFrame) -> pd.DataFrame:
    """Columnas bajo 0.063 mm en 0 para las muestras de prueba (E36).

    Por qué: las muestras de prueba (serie HPC_) solo se tamizaron; el tamiz más
    fino es 0.063 mm, así que su etiqueta no reparte la masa por debajo (figura 5
    del preprint GRAI3 de los organizadores, Soranzo 2026, SSRN 6361302; idea de
    la libreta de Sadam Torres, versión 6). Las de entrenamiento sí tienen
    hidrómetro hasta 0.002 mm, por eso no se tocan y la validación no cambia.
    Es un dato sobre cómo se midió la etiqueta, no algo que se vea en la foto.
    """
    P = P.copy()
    prueba = ~P.index.isin(etiquetas.index)
    P.loc[prueba, ["0.002", "0.0063", "0.02"]] = 0.0
    return P


def estereologia(fotos: pd.DataFrame, ppm_obj: float = 14.0, tesela_mm: float = 60,
                 n_teselas: int = 6, n_jobs: int | None = None) -> pd.DataFrame:
    """Curva estereológica por foto (columnas st_<diámetro>), con caché en disco.

    `ppm_obj` = resolución de trabajo: las fotos de prueba se reducen a 14 px/mm
    (la del iPhone 14) para que todas se midan igual; las de entrenamiento ya
    están por debajo (~4.5 px/mm) y se usan tal cual.
    """
    if "aug" in fotos:
        fotos = fotos[~fotos["aug"].astype(bool)]  # solo fotos reales
    fotos = fotos.drop_duplicates("ruta").reset_index(drop=True)
    clave = hashlib.md5(("|".join(fotos["ruta"]) + f"{ppm_obj}{tesela_mm}{n_teselas}{ESCALAS_MM}{PX_MIN}v1")
                        .encode()).hexdigest()[:10]
    ruta_cache = CACHE / f"estereologia_{clave}.pkl"
    if ruta_cache.exists():
        return pd.read_pickle(ruta_cache)
    tareas = [(r.ruta, r.ppm, ppm_obj, tesela_mm, n_teselas) for r in fotos.itertuples()]
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    with Pool(n_jobs) as pool:
        res = pool.map(_una_foto, tareas, chunksize=1)
    st = pd.DataFrame([r[0] for r in res], columns=[f"st_{c}" for c in COLUMNAS])
    out = pd.concat([fotos[["ruta", "sample_id", "split", "camara"]], st], axis=1)
    out["ppm_trabajo"] = [r[1] for r in res]
    out["dmin_mm"] = [r[2] for r in res]
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_pickle(ruta_cache)
    return out
