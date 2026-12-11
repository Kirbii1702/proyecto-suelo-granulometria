"""Descarga los datos de la competencia con la API de Kaggle a datos/raw/.

Requisitos (una sola vez):
  1. Entrar a https://www.kaggle.com/competitions/soil-grain-size-from-photos
     y aceptar las reglas ("Join Competition" / "Late Submission").
  2. Kaggle -> Settings -> API -> "Create New Token". Guarda kaggle.json en
     ~/.kaggle/kaggle.json (Linux/Mac) o C:\\Users\\<tú>\\.kaggle\\kaggle.json.
     (O define las variables KAGGLE_USERNAME y KAGGLE_KEY.)

Uso:   uv run python datos/descargar.py
Los datos NO se suben al repositorio (ver .gitignore); este script los trae.
"""
import subprocess
import sys
import zipfile
from pathlib import Path

COMPETENCIA = "soil-grain-size-from-photos"
DESTINO = Path(__file__).resolve().parent / "raw"


def main():
    DESTINO.mkdir(parents=True, exist_ok=True)
    if any(DESTINO.rglob("Training_labels*.csv")):
        print("Los datos ya están en", DESTINO)
        return
    try:
        # kaggle 1.7.x no se puede ejecutar con `python -m kaggle` (no tiene __main__),
        # así que se llama directamente a la función principal de su línea de comandos.
        subprocess.run([sys.executable, "-c", "from kaggle.cli import main; main()",
                        "competitions", "download",
                        "-c", COMPETENCIA, "-p", str(DESTINO)], check=True)
    except subprocess.CalledProcessError:
        sys.exit("Falló la descarga. ¿Aceptaste las reglas de la competencia y tienes ~/.kaggle/kaggle.json?")
    for z in DESTINO.glob("*.zip"):
        with zipfile.ZipFile(z) as f:
            f.extractall(DESTINO)
        z.unlink()
    print("Listo:", sorted(p.name for p in DESTINO.iterdir()))


if __name__ == "__main__":
    main()
