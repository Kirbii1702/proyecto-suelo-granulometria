"""Calcula el lugar equivalente en la tabla privada a partir de tu puntuación.

La competencia ya cerró: un envío tardío recibe puntuación pública y privada
pero no aparece en la tabla. El lugar equivalente es el que tendrías en la
tabla privada final con tu puntuación privada (aquí, menor EMD es mejor).

    1. Leaderboard -> Private -> "Raw Data": guarda el .zip o .csv en leaderboard/
    2. python -m src.lugar 11.73
"""
import sys
import zipfile
from pathlib import Path

import pandas as pd

from .config import RAIZ


def leer_tabla(carpeta: Path = RAIZ / "leaderboard") -> pd.DataFrame:
    for f in sorted(carpeta.glob("*")):
        if f.suffix == ".csv":
            return pd.read_csv(f)
        if f.suffix == ".zip":
            with zipfile.ZipFile(f) as z:
                nombre = next(n for n in z.namelist() if n.endswith(".csv"))
                return pd.read_csv(z.open(nombre))
    raise FileNotFoundError("Descarga la tabla privada (Raw Data) a leaderboard/")


def lugar_equivalente(puntuacion: float, tabla: pd.DataFrame) -> dict:
    col = next(c for c in tabla.columns if c.lower() == "score")
    s = pd.to_numeric(tabla[col], errors="coerce").dropna()
    lugar = int((s < puntuacion).sum()) + 1  # empates: te quedas con el mejor lugar
    n = len(s)
    pct = lugar / n * 100
    puntos = 15 if pct <= 10 else 12 if pct <= 25 else 9 if pct <= 50 else None
    return {"lugar": lugar, "equipos": n, "percentil_%": round(pct, 1), "puntos_rubrica": puntos}


if __name__ == "__main__":
    print(lugar_equivalente(float(sys.argv[1]), leer_tabla()))
