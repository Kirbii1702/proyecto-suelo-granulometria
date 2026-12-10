"""Genera un conjunto de datos SINTÉTICO con la misma estructura que el de Kaggle.

Sirve solo para comprobar que el código corre de punta a punta sin tener los
datos reales (pruebas, integración continua). Los números que salen con estos
datos NO significan nada sobre la competencia.

    python pruebas/generar_sintetico.py /tmp/soil_sint
    SOIL_DATA_DIR=/tmp/soil_sint python -m src.pipeline todo

Cómo se fabrica una foto: para cada intervalo de tamaño de la curva se suma
ruido gaussiano suavizado a la escala física de ese tamaño, con amplitud según
la fracción de masa del intervalo. El color se oscurece/enrojece con los finos.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import COLUMNAS, SOPORTE  # noqa: E402

rng = np.random.default_rng(0)
LOGD = np.log10(SOPORTE)


def curva_aleatoria():
    mu, s = rng.uniform(-2.3, 1.2), rng.uniform(0.35, 1.0)
    F = 100 * norm.cdf((LOGD - mu) / s)
    F[-1] = 100
    return np.round(F, 2)


def foto(F, ppm, lado_largo, borde=True):
    h, w = int(lado_largo * 0.75), lado_largo
    masa = np.diff(np.r_[0, F]) / 100
    img = np.zeros((h, w), np.float32)
    for i in range(len(SOPORTE)):
        d_mm = SOPORTE[i] if i == 0 else np.sqrt(SOPORTE[i] * SOPORTE[i - 1])
        sig = d_mm * ppm / 2
        if sig < 0.3 or sig > w / 4:
            continue
        f = max(1, int(sig / 3))  # ruido a menor resolución y luego se amplía: mucho más rápido
        r = rng.standard_normal((h // f + 1, w // f + 1)).astype(np.float32)
        r = cv2.GaussianBlur(r, (0, 0), sig / f) if sig / f >= 0.3 else r
        r = cv2.resize(r, (w, h), interpolation=cv2.INTER_CUBIC)
        img += np.sqrt(masa[i]) * r / (r.std() + 1e-6)
    finos = F[3] / 100
    base = np.array([150 - 60 * finos, 120 - 40 * finos, 90 - 30 * finos])
    gris = 25 * img + rng.normal(0, 3, img.shape)
    rgb = np.clip(base[None, None, :] + gris[..., None], 0, 255).astype(np.uint8)
    if borde:  # charola blanca alrededor
        m = int(0.07 * w)
        out = np.full((h + 2 * m, w + 2 * m, 3), 235, np.uint8)
        out[m:m + h, m:m + w] = rgb
        rgb = out
    return rgb


def main(dest):
    dest = Path(dest)
    tr = dest / "Training-All_Photos_updated" / "Training-All_Photos_updated"
    te = dest / "Test_All_Photos" / "Test_All_Photos"
    tr.mkdir(parents=True, exist_ok=True)
    te.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "Camera": ["Motorola_Edge", "Samsung_A52", "iPhone14", "iPhone_16"],
        "PPM [px/mm]": [11.492, 26.33, 13.942, 19.525],
        "Resolution width [px]": [4000, 9248, 4032, 5712],
        "Resolution height [px]": [3000, 6936, 3024, 4284],
    }).to_csv(dest / "ppm_updated.csv", index=False)

    ids = [f"{l}{rng.integers(100, 999)}" for l in "FFFFFFFFGGGGGGGGHHHHHHHH"]
    filas = []
    for sid in ids:
        F = curva_aleatoria()
        filas.append([sid] + list(F))
        for cam, ppm_nat, lado_nat in [("Samsung_A52", 26.33, 9248), ("Motorola_Edge", 11.492, 4000)]:
            for n in range(1, rng.integers(2, 4)):
                lado = 1600
                img = foto(F, ppm_nat * lado / lado_nat, lado - int(0.14 * lado / 1.14))
                cv2.imwrite(str(tr / f"{cam}_{sid}_{n:02d}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 75])
    pd.DataFrame(filas, columns=["sample_id"] + COLUMNAS).to_csv(dest / "Training_labels_updated.csv", index=False)

    sitios = ["Audorfring", "Münster", "Kiesgrube_Nord", "Lehm_Sued"]
    sub = []
    for s in sitios:
        F = curva_aleatoria()
        for k, (cam, ppm_nat, lado_nat) in enumerate([("iPhone14", 13.942, 4032), ("iPhone_16", 19.525, 5712)]):
            lado = lado_nat // 3
            img = foto(F, ppm_nat * lado / lado_nat, lado - int(0.14 * lado / 1.14))
            cv2.imwrite(str(te / f"{cam}_HPC_{s} ({k + 1}).JPG"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        sub.append(["HPC_" + s.replace("ü", "ue")] + [round(v, 2) for v in np.cumsum([100 / 11] * 11)])
    pd.DataFrame(sub, columns=["sample_id"] + COLUMNAS).to_csv(dest / "sample_submission.csv", index=False)
    print("sintético listo en", dest)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/soil_sint")
