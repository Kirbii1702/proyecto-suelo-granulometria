"""Línea de comandos para reproducir todo sin abrir las libretas.

    python -m src.pipeline atributos              # extrae y cachea atributos
    python -m src.pipeline experimentos           # corre el catálogo -> experimentos.csv
    python -m src.pipeline experimentos E07 E08   # solo algunos
    python -m src.pipeline envio                  # submission.csv con el mejor en validación
    python -m src.pipeline envio --experimento E07
    python -m src.pipeline todo                   # las tres cosas en orden
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import datos
from .config import COLUMNAS, RAIZ, fijar_semillas
from .experimentos import CATALOGO, POR_ID, correr, mejor_experimento
from .extraccion import extraer, tabla_fotos
from .metrica import es_valida, proyectar_curvas
from .validacion import ajustar, predecir

_FOTOS = None


def fotos_con_atributos(recorte="charola", jpeg=None, aug=(), parches=1) -> pd.DataFrame:
    global _FOTOS
    if _FOTOS is None:
        _FOTOS = tabla_fotos()
    return extraer(_FOTOS, recorte=recorte, jpeg=jpeg, aug=aug, parches=parches)


def cmd_atributos():
    configs = {(e.recorte, e.jpeg, e.aug, e.parches) for e in CATALOGO}
    for recorte, jpeg, aug, parches in sorted(configs, key=str):
        df = fotos_con_atributos(recorte, jpeg, aug, parches)
        print(f"atributos recorte={recorte} jpeg={jpeg} aug={aug} parches={parches}: {df.shape}")


def cmd_experimentos(ids=None):
    etiquetas = datos.cargar_etiquetas()
    for e in CATALOGO:
        if ids and e.id not in ids:
            continue
        r = correr(e, fotos_con_atributos(e.recorte, e.jpeg, e.aug, e.parches), etiquetas)
        f = r["fila"]
        print(f"{e.id}  loso={f['cv_loso']:.2f}  camara={f['cv_camara']:.2f}  "
              f"letra={f['cv_letra']:.2f}  {f['hiperparametros']}  — {e.descripcion}")


def generar_envio(exp_id: str | None = None, salida: Path = RAIZ / "submission.csv") -> pd.DataFrame:
    fijar_semillas()
    exp_id = exp_id or mejor_experimento()
    e = POR_ID[exp_id]
    etiquetas = datos.cargar_etiquetas()
    prueba = datos.cargar_ids_prueba()
    fotos = fotos_con_atributos(e.recorte, e.jpeg, e.aug, e.parches)
    from .atributos import columnas_de
    cols = columnas_de(fotos.columns, e.grupos) if e.grupos else ["ppm"]
    modelo = ajustar(e.fabrica, fotos[fotos.split == "train"], etiquetas.set_index("sample_id"), cols, e.nivel)
    te = fotos[fotos.split == "test"]
    P = predecir(modelo, te, cols, e.nivel)
    from .experimentos import posproceso
    post = posproceso(e, te, fotos[fotos.split == "train"])  # p. ej. estereología medida en las fotos de prueba
    if post is not None:
        P = post(P)
    # ids sin fotos (no debería pasar): curva mediana de entrenamiento
    faltan = [s for s in prueba.sample_id if s not in P.index]
    if faltan:
        print(f"[aviso] {len(faltan)} ids sin fotos; uso la curva mediana")
        med = proyectar_curvas(etiquetas[COLUMNAS].median().values)[0]
        P = pd.concat([P, pd.DataFrame([med] * len(faltan), index=faltan, columns=COLUMNAS)])
    P = P.loc[prueba.sample_id]
    P = pd.DataFrame(proyectar_curvas(P.values), index=P.index, columns=COLUMNAS)
    assert es_valida(P.values), "el envío no cumple las reglas de Kaggle"
    sub = P.round(4).reset_index().rename(columns={"index": "sample_id"})
    sub.columns = ["sample_id"] + list(prueba.columns[1:])  # mismos encabezados que sample_submission
    sub.to_csv(salida, index=False)
    print(f"submission.csv con {len(sub)} muestras usando {exp_id}: {e.descripcion}")
    return sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("comando", choices=["atributos", "experimentos", "envio", "todo"])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--experimento", default=None)
    a = ap.parse_args()
    fijar_semillas()
    if a.comando in ("atributos", "todo"):
        cmd_atributos()
    if a.comando in ("experimentos", "todo"):
        cmd_experimentos(a.ids)
    if a.comando in ("envio", "todo"):
        generar_envio(a.experimento)


if __name__ == "__main__":
    main()
