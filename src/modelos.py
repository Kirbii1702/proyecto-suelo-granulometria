"""Modelos que predicen una curva granulométrica completa (11 valores).

Todos siguen la misma interfaz:  fit(X, Y, grupos=None)  y  predict(X) -> (n, 11)
y SIEMPRE devuelven curvas válidas (no decrecientes, en [0,100], 100 al final).

Por qué no predecir los 11 valores por separado: los valores están muy
correlacionados (una curva es casi una sigmoide en log(d)); con 24 muestras
conviene predecir pocos números que describan la curva. Dos formas:
  * "pca":   la curva se resume con sus primeras componentes principales
             (en entrenamiento, 1 componente explica ~90 % de la varianza).
  * "logit": se transforma cada punto con logit(F/100) — la curva queda casi
             lineal y deja de estar acotada — y se regresa con un modelo lineal.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .config import SOPORTE
from .metrica import emd, proyectar_curvas

EPS = 0.005


class Uniforme(BaseEstimator):
    """Línea base trivial de Kaggle: 9.09 % de masa en cada uno de 11 intervalos."""

    def fit(self, X, Y, grupos=None):
        return self

    def predict(self, X):
        return np.tile(np.cumsum([100 / 11] * 11), (len(X), 1))


class CurvaConstante(BaseEstimator):
    """Predice la misma curva para todos: la media o la mediana de entrenamiento.

    Con métrica L1 (como la EMD) el mejor valor constante en cada punto es la
    MEDIANA, no la media; comparar las dos es un experimento barato y didáctico.
    """

    def __init__(self, estadistico="mediana"):
        self.estadistico = estadistico

    def fit(self, X, Y, grupos=None):
        f = np.median if self.estadistico == "mediana" else np.mean
        self.curva_ = proyectar_curvas(f(np.asarray(Y), axis=0))[0]
        return self

    def predict(self, X):
        return np.tile(self.curva_, (len(X), 1))


class KNNCurva(BaseEstimator):
    """Promedia (o toma la mediana de) las curvas de los k vecinos más cercanos
    en el espacio de atributos estandarizados. No puede extrapolar: nunca
    predice una curva más gruesa que la más gruesa del entrenamiento."""

    def __init__(self, k=3, agregado="mediana"):
        self.k, self.agregado = k, agregado

    def fit(self, X, Y, grupos=None):
        self.esc_ = StandardScaler().fit(X)
        self.nn_ = NearestNeighbors(n_neighbors=min(self.k, len(X))).fit(self.esc_.transform(X))
        self.Y_ = np.asarray(Y, float)
        return self

    def predict(self, X):
        _, idx = self.nn_.kneighbors(self.esc_.transform(X))
        f = np.median if self.agregado == "mediana" else np.mean
        return proyectar_curvas(np.stack([f(self.Y_[i], axis=0) for i in idx]))


class _ObjetivoTransformado(BaseEstimator):
    """Base para modelos lineales sobre una versión transformada de la curva."""

    objetivo = "pca"
    n_comp = 3

    def _a_objetivo(self, Y):
        Y = np.asarray(Y, float)[:, :-1]  # el punto de 200 mm siempre vale 100
        if self.objetivo == "logit":
            p = np.clip(Y / 100, EPS, 1 - EPS)
            return np.log(p / (1 - p))
        if self.objetivo == "pca":
            # al menos 1 componente: en pliegues con 1-2 muestras de entrenamiento
            # (esquema por cámara) len(Y) - 1 podría ser 0
            self.pca_ = PCA(n_components=max(1, min(self.n_comp, len(Y) - 1))).fit(Y)
            return self.pca_.transform(Y)
        return Y  # "directo"

    def _de_objetivo(self, T):
        # Con un solo componente/objetivo, sklearn puede devolver un vector 1D;
        # lo volvemos columna para que siempre sea (muestras, componentes).
        T = np.asarray(T, float)
        if T.ndim == 1:
            T = T[:, None]
        if self.objetivo == "logit":
            Y = 100 / (1 + np.exp(-T))
        elif self.objetivo == "pca":
            Y = self.pca_.inverse_transform(T)
        else:
            Y = T
        return proyectar_curvas(np.column_stack([Y, np.full(len(Y), 100.0)]))


class RidgeCurva(_ObjetivoTransformado):
    """Atributos estandarizados -> Ridge -> objetivo transformado -> curva."""

    def __init__(self, alpha=10.0, objetivo="pca", n_comp=3):
        self.alpha, self.objetivo, self.n_comp = alpha, objetivo, n_comp

    def fit(self, X, Y, grupos=None):
        self.esc_ = StandardScaler().fit(X)
        T = self._a_objetivo(Y)
        self.reg_ = Ridge(alpha=self.alpha).fit(self.esc_.transform(X), T)
        return self

    def predict(self, X):
        return self._de_objetivo(self.reg_.predict(self.esc_.transform(X)))


class PLSCurva(_ObjetivoTransformado):
    """Mínimos cuadrados parciales: busca direcciones de X que expliquen Y.
    Útil cuando hay más atributos que muestras y están correlacionados."""

    def __init__(self, n_componentes=2, objetivo="logit"):
        self.n_componentes, self.objetivo = n_componentes, objetivo

    def fit(self, X, Y, grupos=None):
        self.esc_ = StandardScaler().fit(X)
        T = self._a_objetivo(Y)
        k = min(self.n_componentes, X.shape[1], len(X) - 1)
        self.reg_ = PLSRegression(n_components=k, scale=False).fit(self.esc_.transform(X), T)
        return self

    def predict(self, X):
        return self._de_objetivo(self.reg_.predict(self.esc_.transform(X)))


class BusquedaInterna(BaseEstimator):
    """Elige un hiperparámetro con validación INTERNA dejando-un-grupo-fuera.

    Dentro de cada pliegue externo se vuelve a validar solo con los datos de
    entrenamiento de ese pliegue (validación anidada). Así la puntuación externa
    no está contaminada por la elección del hiperparámetro.
    """

    def __init__(self, fabrica, rejilla, nombre="alpha"):
        self.fabrica, self.rejilla, self.nombre = fabrica, rejilla, nombre

    def fit(self, X, Y, grupos=None):
        X, Y = np.asarray(X), np.asarray(Y)
        grupos = np.arange(len(X)) if grupos is None else np.asarray(grupos)
        unicos = np.unique(grupos)
        if len(unicos) < 3:
            # muy pocos grupos para validar por dentro: usamos el valor central
            # de la rejilla (más regularizado que el mínimo) sin buscar
            self.mejor_ = self.rejilla[len(self.rejilla) // 2]
            self.puntajes_ = {}
            self.modelo_ = self.fabrica(**{self.nombre: self.mejor_}).fit(X, Y, grupos)
            return self
        puntajes = []
        for v in self.rejilla:
            pred = np.zeros_like(Y, dtype=float)
            for g in unicos:
                te = grupos == g
                m = self.fabrica(**{self.nombre: v}).fit(X[~te], Y[~te], grupos[~te])
                pred[te] = m.predict(X[te])
            puntajes.append(emd(Y, pred))
        self.puntajes_ = dict(zip(self.rejilla, puntajes))
        self.mejor_ = self.rejilla[int(np.argmin(puntajes))]
        self.modelo_ = self.fabrica(**{self.nombre: self.mejor_}).fit(X, Y, grupos)
        return self

    def predict(self, X):
        return self.modelo_.predict(X)


NIVELES_CUANTIL = np.array([2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98])  # % que pasa
_LOGD = np.log10(SOPORTE)
_LOG_MIN, _LOG_MAX = np.log10(0.0005), np.log10(200)  # extremos para cerrar la curva


def curva_a_cuantiles(y):
    """Diámetro (log10 mm) en el que la curva cruza cada nivel de NIVELES_CUANTIL."""
    # se agrega un incremento minúsculo para que np.interp vea una curva estrictamente creciente
    yy = np.maximum.accumulate(np.r_[0, y] + np.arange(len(y) + 1) * 1e-6)
    return np.interp(NIVELES_CUANTIL, yy, np.r_[_LOG_MIN, _LOGD])


def cuantiles_a_curva(q):
    """Inverso de curva_a_cuantiles: lee el % que pasa en cada diámetro."""
    xx = np.maximum.accumulate(np.r_[_LOG_MIN, np.sort(q), _LOG_MAX] + np.arange(len(q) + 2) * 1e-6)
    return np.interp(_LOGD, xx, np.r_[0, NIVELES_CUANTIL, 100])


class CuantilesUnAtributo(BaseEstimator):
    """Regresión lineal de los diámetros-cuantil (en log10 mm) contra UN atributo.

    Por qué así: con un solo atributo de escala y un objetivo en log(d), la
    recta sigue subiendo fuera del rango de entrenamiento, es decir, SÍ
    extrapola a suelos más gruesos. Un Ridge con 69 atributos, en cambio,
    encoge la predicción hacia la media de entrenamiento.
    """

    def __init__(self, idx=0, alpha=0.1):
        self.idx, self.alpha = idx, alpha

    def fit(self, X, Y, grupos=None):
        x = np.asarray(X, float)[:, [self.idx]]
        self.esc_ = StandardScaler().fit(x)
        Q = np.array([curva_a_cuantiles(y) for y in np.asarray(Y, float)])
        self.reg_ = Ridge(alpha=self.alpha).fit(self.esc_.transform(x), Q)
        return self

    def predict(self, X):
        x = np.asarray(X, float)[:, [self.idx]]
        Q = self.reg_.predict(self.esc_.transform(x))
        return proyectar_curvas(np.array([cuantiles_a_curva(q) for q in Q]))


class ConAncla(BaseEstimator):
    """Modelo base + "ancla de extrapolación" para suelos más gruesos que el entrenamiento.

    Si el atributo de escala de una foto pasa el máximo visto en entrenamiento,
    la predicción se mueve hacia CuantilesUnAtributo con un peso que crece
    linealmente: 0 en el máximo y 1 a `ancho` unidades más allá. Dentro del rango
    de entrenamiento el resultado es exactamente el del modelo base.
    Idea tomada de la libreta pública de Sadam Torres (citada en el README).
    """

    usa_reales = True  # validacion.ajustar le indica qué renglones son fotos reales (no aumentadas)

    def __init__(self, base, idx, ancho=0.5):
        self.base, self.idx, self.ancho = base, idx, ancho

    def fit(self, X, Y, grupos=None, reales=None):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        self.base_ = self.base.fit(X, Y, grupos)
        # El ancla y el máximo se calculan solo con fotos reales: las copias
        # aumentadas (desenfocadas) inflarían el atributo de escala.
        r = np.ones(len(X), bool) if reales is None else np.asarray(reales, bool)
        self.ancla_ = CuantilesUnAtributo(self.idx).fit(X[r], Y[r])
        self.max_ = X[r, self.idx].max()
        return self

    def peso(self, X):
        return np.clip((np.asarray(X, float)[:, self.idx] - self.max_) / self.ancho, 0, 1)

    def predict(self, X):
        w = self.peso(X)[:, None]
        return proyectar_curvas((1 - w) * self.base_.predict(X) + w * self.ancla_.predict(X))


class Ensamble(BaseEstimator):
    """Promedio ponderado de curvas de varios modelos (sigue siendo válida:
    un promedio de curvas no decrecientes es no decreciente)."""

    def __init__(self, modelos, pesos=None):
        self.modelos, self.pesos = modelos, pesos

    def fit(self, X, Y, grupos=None):
        self.ajustados_ = [m.fit(X, Y, grupos) for m in self.modelos]
        return self

    def predict(self, X):
        w = np.ones(len(self.modelos)) if self.pesos is None else np.asarray(self.pesos, float)
        P = sum(wi * m.predict(X) for wi, m in zip(w, self.ajustados_)) / w.sum()
        return proyectar_curvas(P)
