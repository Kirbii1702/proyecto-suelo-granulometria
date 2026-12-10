# Curvas granulométricas de suelo a partir de fotos

Proyecto integrador de **Reconocimiento de Patrones** (Universidad de Sonora, 2026-2).
Competencia: [Predicting Soil Grain Size Distributions from Images](https://www.kaggle.com/competitions/soil-grain-size-from-photos) (Kaggle).

> ⚠️ **Antes de entregar:** todo lo marcado con `⟨LLENAR⟩` depende de correr el código con los datos reales y de tus envíos a Kaggle. No dejes ninguno: la rúbrica califica que el reporte sea **honesto**, y un número inventado se descubre en la defensa.

| Integrante | Usuario de Kaggle | Qué hizo |
|---|---|---|
| José Emilio Angulo | ⟨LLENAR⟩ | ⟨LLENAR⟩ |
| ⟨LLENAR⟩ | ⟨LLENAR⟩ | ⟨LLENAR⟩ |

---

## 1. El problema

**Qué se predice.** Para cada muestra de suelo, su **curva granulométrica acumulada**: el porcentaje de la masa que es más fino que cada uno de 11 diámetros fijos (0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63 y 200 mm; norma DIN EN ISO 14688-1). La curva es no decreciente, va de 0 a 100 % y vale 100 % en 200 mm. En laboratorio se obtiene con tamizado y sedimentación, lo que lleva días; aquí se intenta estimar con fotos de celular.

**Con qué datos.** 24 muestras de entrenamiento con su curva y varias fotos por muestra (~127 fotos, teléfonos Samsung A52 y Motorola Edge), una tabla de píxeles por milímetro de cada cámara (`ppm_updated.csv`) y fotos de prueba de muestras **nuevas**, de **sitios nuevos**, tomadas con **otras cámaras** (iPhone 14 / 16).

**Métrica.** Distancia de Wasserstein-1 (EMD) entre la curva real y la predicha con el eje de diámetros en log10:

EMD = Σᵢ |Fᵢ − F̂ᵢ| · (log₁₀ dᵢ₊₁ − log₁₀ dᵢ), promediada sobre muestras; va de 0 a 500 y menor es mejor.

**Por qué tiene sentido.** (1) Compara **curvas completas**, no puntos sueltos: es el área entre las dos curvas, así que equivocarse "un poco a la derecha" cuesta poco y equivocarse de tipo de suelo cuesta mucho. (2) El eje logarítmico hace que **cada década de tamaño pese igual**, como en la práctica geotécnica: confundir 2 µm con 20 µm (arcilla vs limo) es tan grave como confundir 2 mm con 20 mm (arena vs grava). (3) Es L1, así que no castiga de más un solo error grande; por eso el mejor valor constante por punto es la **mediana** y no la media.

## 2. Los datos

Hallazgos de la exploración ([`libretas/01-exploracion.ipynb`](libretas/01-exploracion.ipynb)) y qué cambiaron:

| Hallazgo | Consecuencia en el proyecto |
|---|---|
| 24 muestras pero ~5 veces más fotos: las fotos de una muestra no son independientes. | Validamos **por muestra**; separar por foto es una fuga (sección 3). |
| Las curvas están muy correlacionadas entre puntos: ⟨LLENAR: % varianza⟩ con 1 componente principal, ⟨LLENAR⟩ con 2. | El modelo predice pocos números (PCA o curva en escala logit), no 11 independientes. |
| Las cámaras de entrenamiento y prueba son distintas y sus px/mm efectivos también (las fotos de entrenamiento fueron reducidas a ~1600 px). | Toda foto se reescala a **4.5 px/mm** antes de calcular atributos; los atributos se definen en **milímetros**. Validación por **cámara cruzada**. |
| ⟨LLENAR: qué grupos de atributos dependen más de la cámara que de la muestra, tabla ANOVA⟩ | ⟨LLENAR: p. ej. probamos quitar el color, E10⟩ |
| ⟨LLENAR: rango de D50 / % de finos en entrenamiento; ¿hay suelos tan gruesos como los de prueba?⟩ | Riesgo de extrapolación: kNN no puede predecir fuera del rango; modelos lineales sí. |
| No hay faltantes en las etiquetas; las curvas fueron interpoladas en log(d) por los organizadores. | Proyectamos cada predicción a una curva válida (regresión isotónica + recorte). |

Figuras: `figuras/01_curvas.png`, `figuras/01_fotos.png`, `figuras/01_pca_atributos.png`.

## 3. La validación

**Partición.** La prueba de Kaggle tiene muestras nuevas, de sitios nuevos y con cámaras que no aparecen en entrenamiento. Usamos tres esquemas, todos fuera-de-pliegue por **muestra** ([`src/validacion.py`](src/validacion.py)):

- **`loso`** (leave-one-sample-out): todas las fotos de una muestra salen juntas.
- **`camara`** (principal): para cada muestra *s* y cada cámara *c* con que se fotografió, se entrena solo con fotos de **otras muestras** tomadas con **otras cámaras**, y se predicen las fotos de *s* con *c*. Imita el cambio de cámara de la prueba.
- **`letra`**: se deja fuera a la vez cada grupo de ids con la misma letra inicial (hipótesis: misma campaña/sitio). Imita "sitio nuevo".

Los hiperparámetros se eligen con **validación anidada** (dentro de cada pliegue externo se vuelve a validar solo con su entrenamiento), así que la puntuación externa no está sesgada por la búsqueda. El modelo final es el de **menor EMD en `camara`**; el leaderboard nunca se usa para elegir.

**La fuga, medida.** Con el mismo modelo (E07 a nivel foto), 5 pliegues al azar por foto dan ⟨LLENAR⟩ de EMD contra ⟨LLENAR⟩ dejando fuera la muestra (libreta 02). La primera cifra es falsa: el modelo ya vio otras fotos de la misma muestra.

**Validación vs leaderboard** (de `experimentos.csv`; ⟨LLENAR⟩ con al menos 3–4 envíos de experimentos distintos):

| Experimento | EMD `loso` | EMD `camara` | Kaggle público | Kaggle privado |
|---|---|---|---|---|
| E02 curva mediana | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ |
| E05 Ridge-PCA | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ |
| ⟨final⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ | ⟨⟩ |

⟨LLENAR: ¿ordenan igual los modelos? Si no se parecen, qué creemos que pasa. Candidatos: el público tiene ~30 % de un conjunto de prueba ya pequeño (mucho ruido); los iPhones fotografían distinto; la prueba trae suelos más gruesos que los de entrenamiento.⟩

## 4. La línea base y la ruta de mejora

Bitácora completa: [`experimentos.csv`](experimentos.csv) (un renglón por experimento, generado por el código). Cada experimento cambia **una** cosa. Con 24 muestras, diferencias menores a un error estándar (std/√24) no se consideran mejora.

| Id | Cambio | EMD `camara` | ¿Funcionó? |
|---|---|---|---|
| E00 | Curva uniforme (línea base trivial de Kaggle) | ⟨⟩ | referencia |
| E01 | Curva media de entrenamiento | ⟨⟩ | |
| E02 | Curva mediana (óptima para L1) | ⟨⟩ | |
| E03 | kNN (k=3) con todos los atributos | ⟨⟩ | |
| E04 | Ridge → PCA(3), solo textura por escala (DoG + FFT) | ⟨⟩ | |
| E05 | + todos los grupos de atributos | ⟨⟩ | |
| E06 | alpha por validación anidada | ⟨⟩ | |
| E07 | objetivo logit en vez de PCA | ⟨⟩ | |
| E08 | PLS en vez de Ridge | ⟨⟩ | |
| E09 | entrenar a nivel foto y promediar | ⟨⟩ | |
| E10 | sin atributos de color | ⟨⟩ | |
| E11 | recomprimir a JPEG q75 | ⟨⟩ | |
| E12 | recorte central fijo en vez de detectar la charola | ⟨⟩ | |
| E13 | ensamble E07 + E08 + kNN | ⟨⟩ | |

**Lo que no funcionó y por qué:** ⟨LLENAR con al menos dos casos y una explicación para cada uno.⟩

## 5. El modelo final

⟨LLENAR con el experimento ganador; descripción del candidato principal:⟩

1. **Preprocesamiento** ([`src/imagenes.py`](src/imagenes.py)): se detecta la charola por similitud de color en Lab, se recorta con un margen de 3 % y se reescala a 4.5 px/mm con `INTER_AREA`.
2. **Atributos** ([`src/atributos.py`](src/atributos.py), 69 por foto) en unidades físicas: fracción de energía por banda de diferencias de gaussianas (σ = 0.25–16 mm), espectro de potencia radial por bandas de ciclos/mm y su pendiente, desviación estándar local en ventanas de 1–16 mm, estadísticas del gradiente, histogramas LBP (radios 1 y 3 px), propiedades GLCM (distancias 1–8 px) y color en Lab/HSV.
3. **Modelo** ([`src/modelos.py`](src/modelos.py)): atributos estandarizados → Ridge → logit(F/100) en los 10 primeros puntos → sigmoide → proyección isotónica a curva válida.
4. **Hiperparámetros**: alpha ∈ {0.3, 1, 3, 10, 30, 100, 300} elegido por LOSO interno (anidado). Elegido con todo el entrenamiento: ⟨LLENAR, columna `hiperparametros`⟩.
5. **Tiempo**: extraer atributos ⟨LLENAR⟩ min (una vez, luego queda en caché); entrenar y predecir < 1 s.

## 6. El resultado

| | |
|---|---|
| Envío final | ⟨LLENAR: experimento⟩ |
| Puntuación pública | ⟨LLENAR⟩ |
| Puntuación privada | ⟨LLENAR⟩ |
| Lugar equivalente (tabla privada) | ⟨LLENAR⟩ de ⟨1 071⟩ equipos (`python -m src.lugar <privada>`) |
| Línea base trivial (curva uniforme) en Kaggle | ⟨LLENAR⟩ |

Capturas: [`leaderboard/envio_final.png`](leaderboard/) y [`leaderboard/tabla.png`](leaderboard/).

## 7. Qué haríamos con más tiempo

- **Estereología de granos**: segmentar granos a resolución nativa en las fotos de prueba (14–20 px/mm permite ver arena de 0.2 mm) y convertir áreas a fracción de masa (principio de Delesse), sin entrenamiento, para la parte gruesa de la curva.
- **Extrapolación a suelos más gruesos** que cualquiera de entrenamiento (cantos): un modelo de un solo atributo de escala que extrapole linealmente en log(d).
- **Embeddings de una CNN preentrenada** (p. ej. DINOv2 o ConvNeXt congelados) con Ridge encima, validados con el mismo esquema de cámara cruzada.
- **Aumentación de cámara**: simular otras resoluciones, ruido y balance de blancos en entrenamiento.
- Más envíos para medir mejor la relación validación–leaderboard.

## 8. Equipo y uso de IA

**Qué hizo cada integrante:** ⟨LLENAR (tabla al inicio)⟩.

**Uso de IA (declaración).** Usamos **Claude (Anthropic)** como asistente para: proponer la estructura del repositorio y el plan de experimentos; escribir la primera versión del código de `src/`, de las cuatro libretas y del generador de datos sintéticos (`pruebas/`); y redactar el borrador de este README y una guía de estudio. ⟨LLENAR: qué revisaron, cambiaron o escribieron ustedes; qué decisiones tomaron con base en sus resultados; y si usaron IA para algo más⟩. Todo el código fue leído y lo podemos explicar línea por línea; los resultados y las conclusiones vienen de correr el código nosotros mismos.

**Ideas de terceros (citadas):**
- Normalizar todas las fotos a una escala física común y recalcular los px/mm efectivos a partir del tamaño real del archivo; detectar la charola por color en Lab; los valores de respaldo de px/mm por cámara y el patrón de nombres de archivo: libreta pública de Sadam Torres, [Soil PSD – Physics, Not Deep Learning](https://www.kaggle.com/code/sadamtorres/soil-psd-physics-not-deep-learning). Nuestra implementación es propia y más simple.

## 9. Cómo reproducirlo

Requisitos: [uv](https://docs.astral.sh/uv/), una cuenta de Kaggle con las reglas de la competencia aceptadas y `~/.kaggle/kaggle.json` (Kaggle → Settings → API → Create New Token).

```bash
git clone <URL-del-repositorio> && cd <repositorio>
uv sync                                    # entorno exacto (uv.lock, Python 3.12)
uv run python datos/descargar.py           # descarga y descomprime a datos/raw/
uv run python -m src.pipeline todo         # atributos -> experimentos.csv -> submission.csv
```

`submission.csv` queda en la raíz. Pasos sueltos: `uv run python -m src.pipeline atributos | experimentos [E07 ...] | envio [--experimento E07]`.
Sin uv: `python -m venv .venv && pip install -r requirements.txt` y los mismos comandos con `python`.
Libretas, en orden: `uv run jupyter lab libretas/`. Semilla fija en `src/config.py` (`SEMILLA = 2026`); los modelos son deterministas.

Prueba sin datos reales: `uv run python pruebas/generar_sintetico.py /tmp/sint && SOIL_DATA_DIR=/tmp/sint SOIL_BITACORA=/tmp/exp.csv uv run python -m src.pipeline todo`.

```
├── README.md              este reporte
├── pyproject.toml, uv.lock, requirements.txt
├── datos/descargar.py     descarga con la API de Kaggle (los datos no se suben)
├── libretas/              01-exploracion · 02-validacion-y-linea-base · 03-modelos · 04-envio-final
├── src/                   config · datos · imagenes · atributos · extraccion · modelos
│                          validacion · experimentos · pipeline · metrica · lugar
├── experimentos.csv       bitácora: un renglón por experimento
├── figuras/               gráficas generadas por las libretas
├── leaderboard/           capturas de envíos y de la tabla
└── pruebas/               generador de datos sintéticos
```

Licencia: MIT (ver `LICENSE`).
