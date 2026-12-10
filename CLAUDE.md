# CLAUDE.md — Proyecto integrador de Reconocimiento de Patrones

## Contexto
- Proyecto integrador de **Reconocimiento de Patrones** (Universidad de Sonora, 2026-2). Enunciado: https://ml-unison.github.io/proyecto/
- Competencia de Kaggle: **Predicting Soil Grain Size Distributions from Images** (`soil-grain-size-from-photos`). Ya cerró; se hacen **late submissions**. Lo que cuenta es el **lugar equivalente** en la tabla privada (1 071 equipos).
- Hay que predecir la curva granulométrica acumulada (11 diámetros, de 0.002 a 200 mm) a partir de fotos. Métrica: EMD log-ponderada (`src/metrica.py`), menor es mejor, rango de 0 a 500.
- Rúbrica: 60 puntos el repositorio (validación 15, ruta de modelado 15, exploración 10, reproducibilidad 10, reporte 10), 15 el resultado y 25 la defensa oral individual. Se califica **cómo** se trabajó, no solo el lugar.
- Escribe siempre en **español** (código, comentarios, README, libretas y mensajes).

## Estado actual
- El código está completo y probado de punta a punta **solo con datos sintéticos** (`pruebas/generar_sintetico.py`). Todavía no se ha corrido con los datos reales.
- `experimentos.csv` solo tiene el encabezado. El README tiene marcas `⟨LLENAR⟩` donde van los resultados reales.

## Comandos
```bash
uv sync                                         # entorno exacto (uv.lock, Python 3.12)
uv run python datos/descargar.py                # datos -> datos/raw/ (requiere ~/.kaggle/kaggle.json y reglas aceptadas)
uv run python -m src.pipeline atributos         # extrae y cachea atributos (datos/cache/)
uv run python -m src.pipeline experimentos      # corre E00–E13 -> experimentos.csv
uv run python -m src.pipeline experimentos E07  # solo algunos
uv run python -m src.pipeline envio             # submission.csv con el mejor en cv_camara
uv run python -m src.pipeline envio --experimento E05
uv run python -m src.lugar <puntuacion_privada> # lugar equivalente (tabla privada en leaderboard/)
uv run jupyter nbconvert --to notebook --execute --inplace libretas/0X-*.ipynb
```
Variables útiles: `SOIL_DATA_DIR`, `SOIL_CACHE_DIR`, `SOIL_BITACORA`. Si cambias atributos o el preprocesamiento, **borra `datos/cache/`**.

## Mapa del código (`src/`)
- `config.py`: constantes (diámetros, pesos log, `PPM_COMUN=4.5`, px/mm de respaldo, `SEMILLA=2026`).
- `datos.py`: localiza archivos, lee etiquetas, ids y ppm; reconoce cámara e id en el nombre de cada foto.
- `imagenes.py`: recorte de la charola (Lab) y reescalado a 4.5 px/mm.
- `atributos.py`: 69 atributos en 7 grupos (dog, fft, std, grad, lbp, glcm, color).
- `extraccion.py`: tabla de fotos con px/mm efectivo; extracción en paralelo con caché.
- `modelos.py`: Uniforme, CurvaConstante, KNNCurva, RidgeCurva, PLSCurva, BusquedaInterna (anidada) y Ensamble. Todos devuelven curvas válidas.
- `validacion.py`: esquemas `loso`, `camara` (el principal), `letra` y `fotos` (incorrecto a propósito, para demostrar la fuga).
- `experimentos.py`: catálogo E00–E13 y bitácora. `pipeline.py`: línea de comandos. `lugar.py`: lugar equivalente.

## Reglas (no negociables)
1. **Nunca inventes números.** Todo resultado del README sale de correr el código o de Kaggle. Si falta un dato, deja `⟨LLENAR⟩`.
2. **Elige modelos solo con validación** (`cv_camara`), nunca con el leaderboard. El leaderboard solo se anota y se compara.
3. **Nunca valides separando por foto** (es fuga). La unidad de validación es la muestra.
4. **Pregúntame antes de cada envío a Kaggle** y antes de aceptar reglas, crear repositorios o hacer push.
5. **No toques ni muestres `kaggle.json`** ni ninguna credencial. No subas datos al repositorio (`datos/raw/` está en `.gitignore`).
6. **No hagas commits por mí** salvo que te lo pida: cada integrante debe subir sus propios commits.
7. Si usas una idea o código de una libreta o discusión pública, **cítala con su liga** en el README (sección 8). Ya está citada la libreta de Sadam Torres.
8. Cada experimento nuevo cambia **una sola cosa**: agrégalo a `CATALOGO` con el siguiente id (E14, …) y anótalo en la bitácora aunque no funcione. "Lo que no funcionó" también vale puntos.
9. Con 24 muestras, una diferencia menor a un error estándar (std/√24) **no** es una mejora.
10. Mantén el código simple y explicable: en la defensa oral tengo que poder explicar cada función. Comenta en español el porqué, no solo el qué.

## Revisiones con los datos reales (antes de confiar en resultados)
- Todas las fotos tienen cámara e id reconocidos (no deben aparecer avisos de "sin id reconocido").
- `cargar_ppm()` coincide con `ppm_updated.csv`; el px/mm efectivo da ≈ 4.5 en train y ≈ 14–20 en test.
- El recorte de la charola deja solo suelo (`figuras/01_fotos.png`); si falla, compara con E12.
- E00 (curva uniforme) da ≈ 102 en validación: confirma la métrica.
- `submission.csv` pasa `es_valida` y tiene los mismos encabezados que `sample_submission.csv`.

## Pendientes
1. `uv sync`, descargar los datos y correr `python -m src.pipeline todo`; corregir lo que falle con los datos reales.
2. Ejecutar las 4 libretas con salidas y gráficas guardadas en `figuras/`.
3. Proponerme 3 o 4 envíos de experimentos distintos (p. ej. E02, E05, E07 y el final), hacerlos solo con mi visto bueno y anotar `kaggle_public` y `kaggle_private` en `experimentos.csv`.
4. Calcular el lugar equivalente con la tabla privada que yo guarde en `leaderboard/`.
5. Llenar en el README los `⟨LLENAR⟩` que dependen de resultados. Las celdas ✍️ de las libretas son para mis conclusiones, así que propónmelas en lugar de escribirlas en mi nombre. Lo de equipo, usuarios y uso de IA lo lleno yo.
6. Si el tiempo alcanza, proponer mejoras (ver "Qué haríamos con más tiempo" en el README) y medirlas como experimentos nuevos.
