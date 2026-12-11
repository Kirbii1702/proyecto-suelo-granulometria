# Curvas granulométricas de suelo a partir de fotos

Proyecto integrador de **Reconocimiento de Patrones** (Universidad de Sonora, 2026-2).
Competencia: [Predicting Soil Grain Size Distributions from Images](https://www.kaggle.com/competitions/soil-grain-size-from-photos) (Kaggle).

| Integrante | Usuario de Kaggle | Qué hizo |
|---|---|---|
| José Emilio Angulo Bermúdez | Jose Emilio Angulo | Proyecto individual: todo (exploración, validación, experimentos E00–E38, envíos a Kaggle y reporte), con la asistencia de IA declarada en la sección 8. |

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
| 24 muestras pero ~5 veces más fotos: las fotos de una muestra no son independientes. | Validé **por muestra**; separar por foto es una fuga (sección 3). |
| Las curvas están muy correlacionadas entre puntos: 91.4 % de la varianza con 1 componente principal, 97.6 % con 2 (99.0 % con 3). | El modelo predice pocos números (PCA o curva en escala logit), no 11 independientes. |
| Las cámaras de entrenamiento y prueba son distintas y sus px/mm efectivos también (las fotos de entrenamiento fueron reducidas a ~1600 px). | Toda foto se reescala a **4.5 px/mm** antes de calcular atributos; los atributos se definen en **milímetros**. Validación por **cámara cruzada**. |
| ANOVA por grupo de atributos (F por cámara / F por muestra): fft 1.2 / 32.4, dog 1.3 / 40.8, grad 1.9 / 58.4, lbp 2.8 / 25.8, glcm 2.8 / 33.6, std 5.1 / 20.1, **color 34.1 / 13.0**. Solo el color depende más de la cámara que de la muestra. | Probé quitar el color (E10): no cambió `camara` (56.95 vs 58.05 de E07, dentro de un error estándar) pero sí `letra` (75.35 vs 156.82). |
| En entrenamiento el D50 va de 0.021 a 6.13 mm y los finos (< 0.063 mm) de 0.8 % a 89.6 %. Hay dos grupos: 11 muestras finas (D50 ≤ 0.21 mm) y 13 gruesas (D50 ≥ 0.81 mm), sin nada entre 0.21 y 0.81 mm. No conozco el D50 de las muestras de prueba (no tienen etiqueta). | Riesgo de extrapolación: kNN no puede predecir fuera del rango; modelos lineales sí. Con kNN (E03) 7 de las 10 muestras de prueba recibieron exactamente la misma curva. |
| No hay faltantes en las etiquetas; las curvas fueron interpoladas en log(d) por los organizadores. | Cada predicción se proyecta a una curva válida (regresión isotónica + recorte). |

Figuras: `figuras/01_curvas.png`, `figuras/01_fotos.png`, `figuras/01_pca_atributos.png`.

## 3. La validación

**Partición.** La prueba de Kaggle tiene muestras nuevas, de sitios nuevos y con cámaras que no aparecen en entrenamiento. Usé tres esquemas, todos fuera-de-pliegue por **muestra** ([`src/validacion.py`](src/validacion.py)):

- **`loso`** (leave-one-sample-out): todas las fotos de una muestra salen juntas.
- **`camara`** (principal): para cada muestra *s* y cada cámara *c* con que se fotografió, se entrena solo con fotos de **otras muestras** tomadas con **otras cámaras**, y se predicen las fotos de *s* con *c*. Imita el cambio de cámara de la prueba.
- **`letra`**: se deja fuera a la vez cada grupo de ids con la misma letra inicial (hipótesis: misma campaña/sitio). Imita "sitio nuevo".

Los hiperparámetros se eligen con **validación anidada** (dentro de cada pliegue externo se vuelve a validar solo con su entrenamiento), así que la puntuación externa no está sesgada por la búsqueda. El modelo final es el de **menor EMD en `camara`**; el leaderboard nunca se usa para elegir.

**La fuga, medida.** Con el mismo modelo (E07 a nivel foto), 5 pliegues al azar por foto dan 33.66 de EMD contra 39.74 dejando fuera la muestra (libreta 02). La primera cifra es falsa: el modelo ya vio otras fotos de la misma muestra.

**Validación vs leaderboard** (de `experimentos.csv`; 17 envíos de experimentos distintos):

| Experimento | EMD `loso` | EMD `camara` | Kaggle público | Kaggle privado |
|---|---|---|---|---|
| E00 curva uniforme | 102.02 | 102.02 | 125.64 | 113.41 |
| E02 curva mediana | 97.25 | 99.53 | 90.28 | 68.94 |
| E03 kNN k=3 | 46.48 | 42.40 | 85.10 | 94.04 |
| E09 Ridge logit, a nivel foto | 39.74 | 48.51 | 57.63 | 47.59 |
| E13 ensamble E07 + E08 + kNN | 43.72 | 50.69 | 59.96 | 76.85 |
| E16 E09 + copias que simulan otra cámara | 37.95 | 40.72 | 60.67 | 47.23 |
| E26 E16 sin atributos LBP | 38.02 | 40.13 | 67.26 | 56.38 |
| E28 E16 + ancla de extrapolación | 37.98 | 40.67 | 41.17 | 47.23 |
| E30 E28 + estereología (2, 6.3 y 20 mm) | 37.95 | 40.56 | 49.24 | 44.75 |
| E31 E30 + arena limpia (5 % de finos) | 37.95 | 40.56 | 44.31 | 30.43 |
| E32 E31 + 0.2 mm interpolado en arenas | 37.95 | 40.56 | 42.64 | 24.70 |
| E33 E32 + estereología a ~9 px calibrada | 37.98 | 40.06 | 47.51 | 22.27 |
| E34 E33 + extrapolar a resolución infinita | 37.54 | 39.66 | 48.61 | 25.98 |
| E35 E33 con peso 1.0 a la estereología | 39.38 | 40.58 | 58.48 | 23.90 |
| E36 E33 + 0 bajo 0.063 mm en prueba | 37.98 | 40.06 | 44.95 | 20.81 |
| E37 E36 + finos de arena de las etiquetas | 37.98 | 40.06 | 44.39 | 20.08 |
| E38 E37 + cola gruesa medida en arenas | 37.98 | 40.06 | 44.17 | 18.92 |

**¿Ordenan igual?** No. En `camara` el orden es E03 < E09 < E13 < E02; en la tabla privada es E09 < E02 < E13 < E03. El mejor en validación (E03) fue el peor en Kaggle privado, incluso peor que la curva mediana sin imagen. Lo que observé: kNN solo puede devolver curvas de entrenamiento y, en la prueba, 7 de las 10 muestras recibieron exactamente la misma curva (las Airbus y las Kleinkummerfeld), lo que sugiere que las fotos de iPhone se parecen a una sola muestra de entrenamiento y que el modelo no distingue entre ellas. Es una hipótesis, no la comprobé. Otros candidatos: la prueba tiene solo 10 muestras (mucho ruido entre público y privado, E02 pasa de 90.3 a 68.9) y los iPhones fotografían distinto de las cámaras de entrenamiento. Además E03 tenía la desviación más alta en validación (33.8). Por regla, el modelo se elige por validación y no por el leaderboard; esto queda como un hallazgo del reporte.

Lo mismo pasó en la segunda ronda: E26 y E16 están empatados en `camara` (40.13 vs 40.72, diferencia mucho menor que un error estándar ≈ 5.7), pero en la tabla privada E26 quedó 9 puntos peor (56.38 vs 47.23). Con 10 muestras de prueba, una sola muestra difícil puede mover tanto el puntaje (sección 4, "Diagnóstico de la prueba").

En la tercera ronda (E28–E33) `camara` casi no se mueve (40.06–40.67) mientras el privado baja de 47.23 a 22.27. La razón es que esas correcciones atacan suelos que **no existen en entrenamiento** (más gruesos que todo, o arenas limpias medidas a resolución nativa), así que `camara` no puede verlas. El esquema `letra`, que deja fuera sitios completos, sí las ve en parte: baja de 149.69 (E16) a 69.38 (E33). Además, el público y el privado se mueven distinto: E28 solo cambia la curva de HPC_Muenster y mejoró el público de 60.67 a 41.17 sin mover el privado (47.23 en los dos), lo que indica que esa muestra está en la parte pública.

## 4. La línea base y la ruta de mejora

Bitácora completa: [`experimentos.csv`](experimentos.csv) (un renglón por experimento, generado por el código). Cada experimento cambia **una** cosa. Con 24 muestras, diferencias menores a un error estándar (std/√24) no se consideran mejora.

| Id | Cambio | EMD `camara` | ¿Funcionó? |
|---|---|---|---|
| E00 | Curva uniforme (línea base trivial de Kaggle) | 102.02 | referencia |
| E01 | Curva media de entrenamiento | 89.92 | sí, −12 respecto a E00 |
| E02 | Curva mediana (óptima para L1) | 99.53 | no: peor que E01 (+9.6) |
| E03 | kNN (k=3) con todos los atributos | 42.40 | sí en validación, −47 respecto a E01; en Kaggle privado fue el peor (94.04) |
| E04 | Ridge → PCA(3), solo textura por escala (DoG + FFT) | 53.57 | sí respecto a E01 (−36), pero peor que E03 en validación |
| E05 | + todos los grupos de atributos | 53.87 | no (+0.3 respecto a E04) |
| E06 | alpha por validación anidada | 55.87 | no (+2.0 respecto a E05) |
| E07 | objetivo logit en vez de PCA | 58.05 | no (+2.2 respecto a E06) |
| E08 | PLS en vez de Ridge | 60.24 | no (+2.2 respecto a E07) |
| E09 | entrenar a nivel foto y promediar | 48.51 | sí (−9.5 respecto a E07, ≈ 1.7 errores estándar); el mejor en Kaggle privado (47.59) |
| E10 | sin atributos de color | 56.95 | no en `camara` (−1.1); en `letra` bajó de 156.82 a 75.35 |
| E11 | recomprimir a JPEG q75 | 57.63 | no (−0.4 respecto a E07) |
| E12 | recorte central fijo en vez de detectar la charola | 56.95 | no (−1.1 respecto a E07): el detector de charola no aporta una diferencia medible |
| E13 | ensamble E07 + E08 + kNN | 50.69 | sí respecto a E07 (−7.4), no respecto a E09 |

Con 24 muestras, el error estándar de `camara` ronda 4.6–6.9 (std/√24), así que solo cuentan como mejora las diferencias mayores a ese valor.

**Segunda ronda: aumentación y parches (E14–E27).** Todos parten de E09 (Ridge logit a nivel foto). Las copias aumentadas solo se usan para entrenar: nunca entran a un pliegue de evaluación ([`src/validacion.py`](src/validacion.py)), y se generan solo para fotos de entrenamiento ([`src/imagenes.py`](src/imagenes.py), función `aumentar`). Referencia: E09 = 48.51 en `camara`; un error estándar ≈ 5.5.

| Id | Cambio | Atributos | EMD `camara` | ¿Funcionó? |
|---|---|---|---|---|
| E14 | + copia con brillo 0.8× / 1.2× | 69 | 49.21 | no (+0.7 respecto a E09) |
| E15 | + copia rotada 90/180/270° | 69 | 48.19 | no (−0.3) |
| E16 | + copia que simula otra cámara (desenfoque, ruido, balance de color) | 69 | 40.72 | sí (−7.8 respecto a E09, ≈ 1.4 errores estándar); en Kaggle privado 47.23, el mejor envío |
| E17 | las tres aumentaciones juntas | 69 | 40.82 | no respecto a E16 (+0.1) |
| E18 | E09 sin color | 62 | 46.81 | no (−1.7 respecto a E09) |
| E19 | 4 copias de cámara por foto en vez de 1 | 69 | 42.82 | no (+2.1 respecto a E16) |
| E20 | solo la parte de nitidez de E16 | 69 | 47.39 | no: la nitidez sola no basta |
| E21 | solo la parte de color y ruido de E16 | 69 | 49.12 | no: el color solo tampoco; se necesitan las dos |
| E22 | aumentación de cámara más fuerte | 69 | 40.99 | no respecto a E16 (+0.3) |
| E23 | parches 2×2 (cada foto = 4 renglones) | 69 | 46.56 | no (−2.0 respecto a E09) |
| E24 | parches 2×2 + copia de cámara | 69 | 40.94 | no respecto a E16 (+0.2) |
| E25 | parches 3×3 | 69 | 45.99 | no (−2.5 respecto a E09) |
| E26 | E16 sin LBP | 49 | 40.13 | empate con E16 (−0.6); en Kaggle privado 56.38, peor que E16 |
| E27 | E16 sin LBP ni color | 42 | 45.85 | no (+5.1 respecto a E16) |

La única mejora de la segunda ronda es la **aumentación de cámara** (E16). Lo demás queda dentro de un error estándar de E09 o de E16.

**Diagnóstico de la prueba** (script de análisis sobre los atributos de E16; no usa etiquetas de prueba porque no existen). Medí, para cada muestra de prueba, su distancia al vecino más cercano de entrenamiento en el espacio estandarizado de atributos, dividida entre la distancia típica entre muestras de entrenamiento:
- **Todas las muestras de prueba están fuera de la nube de entrenamiento**: entre 2.3 y 7.4 veces la distancia típica. Los modelos extrapolan en las 10.
- **HPC_Muenster es la más rara** (7.35 veces; 45 % de sus atributos fuera del rango de entrenamiento; sus fotos varían mucho entre sí). Los modelos no se ponen de acuerdo con ella: su D50 predicho va de 1.0 a 4.3 mm según el modelo.
- **Las 7 muestras de iPhone 16 tienen el mismo vecino más cercano** (H666), lo que explica que kNN (E03) les diera la misma curva.
- **Los grupos que más se desplazan** entre entrenamiento y prueba son LBP (distancia 4.35) y color (4.27). Por eso probé E26 y E27: quitar LBP acerca la prueba (distancia mediana de 2.86 a 2.42; atributos fuera de rango de 26 % a 21 %) sin perder validación, pero en Kaggle privado empeoró; quitar también el color empeora la validación y deja a HPC_Muenster aún más lejos (12.94).
- **En entrenamiento**, las muestras con más error fuera de pliegue son H038 (125), H037 (93) y H516 (77): D50 intermedio, justo en el hueco entre suelos finos y gruesos (sección 2).

**Tercera ronda: correcciones físicas (E28–E33).** El diagnóstico dice que la prueba está fuera de lo que el entrenamiento cubre, así que ningún ajuste del regresor lo arregla. Adapté las ideas de la libreta pública de Sadam Torres (citada en la sección 8), una a la vez, y medí cada una con mi validación donde fue posible. El código nuevo está en [`src/estereologia.py`](src/estereologia.py) (medir granos en la foto) y en `ConAncla` de [`src/modelos.py`](src/modelos.py). Las correcciones de estereología se aplican a la curva ya predicha (`posproceso` en [`src/experimentos.py`](src/experimentos.py)); en validación se aplican a las predicciones fuera de pliegue.

| Id | Cambio | `camara` | `letra` | ¿Se pudo validar? | Privado (lugar) |
|---|---|---|---|---|---|
| E16 | referencia | 40.72 | 149.69 | — | 47.23 (454) |
| E28 | + **ancla de extrapolación**: si el centro de escala de la textura (`dog_centro_log2mm`) pasa el máximo de las fotos reales de entrenamiento, la curva se mueve hacia un modelo de un solo atributo que predice los diámetros-cuantil en log(d) y sí extrapola | 40.67 | 76.55 | sí: en `letra`, 10 muestras bajan entre 149 y 203 puntos cada una | 47.23 (454); solo cambia HPC_Muenster |
| E29 | + **estereología** mezclada 50/50 en 6.3 y 20 mm | 40.56 | 74.48 | sí: en entrenamiento la estereología se equivoca 6.8 puntos en 6.3 mm y 6.4 en 20 mm, pero el regresor ya acertaba ahí: empate | no se envió |
| E30 | + estereología también en 2 mm, solo donde 2 mm mide ≥ 25 px (la resolución a la que se validó) | 40.56 | 74.48 | no: en entrenamiento 2 mm mide ~9 px y nunca se activa | 44.75 (433) |
| E31 | + **arena limpia**: 5 % de finos (< 0.063 mm) si la estereología ve ≥ 85 % bajo 2 mm | 40.56 | 74.48 | no: supuesto físico (ver abajo) | 30.43 (279) |
| E32 | + en arenas, 0.2 mm **interpolado** en log(d) entre 0.063 y 0.63 mm | 40.56 | 74.48 | solo con H616, la única arena limpia: 50.3 % contra 47.7 % real | 24.70 (232) |
| E33 | + estereología a **~9 px calibrada** con una recta aprendida en entrenamiento (2 mm) y aplicada en prueba (0.63 mm) | 40.06 | 69.38 | sí: la recta baja el error de la estereología de 19.6 a 10.4 (dejando una muestra fuera) | 22.27 (211) |

Detalles Importantes:
- **Por qué el ancla usa solo fotos reales.** Las copias aumentadas están desenfocadas y su textura parece más gruesa; con ellas el máximo de entrenamiento subía de 0.04 a 0.31 y el ancla casi no se activaba (peso 0.18 en vez de 0.67 para HPC_Muenster). `validacion.ajustar` le indica al ancla qué renglones son reales. El ancho de la rampa (0.5 en log2 mm) es el de la libreta, no lo ajusté.
- **Por qué la estereología solo se usa con ≥ 25 px por diámetro.** Es la resolución a la que la validé (6.3 mm a ~4.5 px/mm ≈ 28 px: error 6.8). A ~9 px (2 mm en entrenamiento) el error sube a 19.0 y la estereología marca sistemáticamente de menos. E33 aprovecha justo eso: el sesgo a ~9 px es casi una constante (la recta es real ≈ 18.8 + 0.985 × estereología), y 0.63 mm en las fotos de prueba (14 px/mm) también mide ~9 px. Supuesto que no comprobé: que el sesgo depende de los píxeles por grano y no del tipo de suelo (la recta se aprendió con gravas y limos y se aplica a arenas).
- **E31 y E32 son supuestos, no aprendizaje.** De las 11 muestras finas de entrenamiento, 10 son limosas; solo H616 es arena limpia (2.8 % de finos). Por eso el regresor le asigna 20–30 % de limo a toda arena, y la validación no puede corregirlo ni medir la corrección. El 5 % es el valor de la libreta. La interpolación de 0.2 mm falla en suelos limosos (error medio 8.2 en las 11 muestras finas), por eso solo se aplica a las que la estereología ve como arena.
- **Qué tanto usé el leaderboard.** Ninguna de estas correcciones se ajustó viendo el puntaje (no probé otros valores de 5 %, 0.5 ni 25 px). Pero la libreta de la que vienen sí reporta su avance en el leaderboard público, y yo seguí agregando pasos porque el privado mejoraba. E31 y E32 no tienen otra evidencia que esa, y así hay que presentarlas.
- **Tiempo**: la estereología de las 35 fotos de prueba tarda ~12 min (en paralelo, 12 hilos de CPU) y la de entrenamiento ~2 min; queda en caché.

**Cuarta ronda: ajustes que validé (E34, E35) y supuestos sobre la prueba (E36–E38).**

| Id | Cambio | `camara` | `letra` | ¿Se pudo validar? | Privado (lugar) |
|---|---|---|---|---|---|
| E34 | E33, pero la estereología a ~9 px se mide a tres resoluciones y se extrapola a resolución infinita antes de la recta | 39.66 | 69.42 | sí: empata con E33. En entrenamiento la extrapolación sola baja el error en 2 mm de 21.5 a 12.8, pero la recta de E33 ya daba 10.3 | 25.98 (242) |
| E35 | E33 con peso 1.0 a la estereología en vez de 0.5 | 40.58 | 63.31 | sí: barrido 0.25/0.5/0.75/1.0 → `camara` 40.17/40.06/40.26/40.58, empate; 0.5 es el mejor | 23.90 (227) |
| E36 | E33 + 0 en 0.002, 0.0063 y 0.02 mm para las muestras de prueba | 40.06 | 69.38 | no: es un dato sobre cómo se midió la etiqueta de prueba (ver abajo) | 20.81 (195) |
| E37 | E36 con los finos de arena limpia tomados de las etiquetas (2.8 %, H616) en vez del 5 % elegido a mano | 40.06 | 69.38 | no: supuesto físico, pero el valor sale de los datos | 20.08 (190) |
| E38 | E37 + en las arenas, 6.3 y 20 mm salen solo de la estereología y 63 mm = 100 % | 40.06 | 69.38 | en parte: es la resolución a la que validé la estereología (error 6.8 en 6.3 mm, 6.4 en 20 mm); en entrenamiento ninguna muestra se ve como arena | 18.92 (178) |

- **E34 y E35 confirman la regla 2.** Ninguna superó a E33 en `camara`, y en Kaggle las dos salieron peor. `letra` prefería E35 (63.31) y se equivocó: por eso elegí con `camara`.
- **E36: las muestras de prueba solo se tamizaron.** Las de entrenamiento tienen hidrómetro hasta 0.002 mm; las de prueba (serie HPC_) solo pasaron por tamices, y el más fino es de 0.063 mm. Su etiqueta no reparte la masa por debajo (figura 5 del preprint de los organizadores, citado en la sección 8). Por eso pongo 0 en esas tres columnas y conservo el % < 0.063 mm. No es algo que se vea en la foto.
- **E36–E38 vienen de la versión 6 de la libreta de Sadam Torres** (18.84 en el privado, la mejor libreta pública que calcula todo desde las fotos). Los implementé uno por uno para saber cuánto aporta cada paso: 22.27 → 20.81 → 20.08 → 18.92. Ninguno se ajustó viendo el puntaje, pero los elegí porque esa libreta reportaba que mejoraban el público, así que hay que presentarlos como supuestos, no como aprendizaje.

**Lo que no funcionó y por qué:**
- **kNN (E03).** Fue el mejor en validación (42.40) y el peor en Kaggle privado (94.04). Lo que sí vi: devuelve curvas de entrenamiento, no extrapola, y 7 de 10 muestras de prueba recibieron la misma curva. Por qué en validación no se notó es hipótesis mía (quizá las muestras dejadas fuera sí tienen vecinos parecidos), no la comprobé.
- **La cadena de ajustes lineales (E05 → E08).** Más atributos, alpha anidado, logit y PLS cambiaron `camara` en 0.3 a 2.2 puntos, todo dentro de un error estándar: con 24 muestras no puedo distinguirlos. PLS (E08) fue el más malo (60.24). Lo que sí ayudó fue entrenar con más renglones, a nivel foto (E09).
- **Armonizar la cámara (E10, E11, E12).** Quitar el color, recomprimir a JPEG y recortar al centro no movieron `camara` (cambios de 0.4 a 1.1). El color sí depende más de la cámara que de la muestra (ANOVA, sección 2), pero eliminarlo no mejoró la validación por cámara.
- **Brillo y rotación (E14, E15).** No movieron `camara`. Mi explicación (no comprobada): casi todos los atributos de textura son relativos (fracciones de energía, histogramas normalizados), así que un cambio de brillo apenas los mueve, y la rotación no cambia la granulometría ni lo que la cámara distorsiona. Lo que sí ayudó fue simular **la cámara** (E16), y solo con nitidez y color juntos (E20 y E21 por separado no bastan).
- **Más aumentación (E17, E19, E22).** Juntar las tres, poner 4 copias por foto o hacer la distorsión más fuerte no mejoró a E16; con 24 muestras, el límite no es el número de renglones.
- **Parches (E23–E25).** Dividir cada foto en 2×2 o 3×3 bajó `camara` 2.0–2.5 respecto a E09, menos de un error estándar; combinado con la aumentación (E24) empata con E16 y tarda el triple.
- **Quitar LBP (E26).** Empata con E16 en validación con 20 atributos menos y acerca la prueba al entrenamiento, pero en Kaggle privado quedó 9 puntos peor (56.38 vs 47.23). Mi hipótesis era que LBP es ruido de cámara; el resultado privado no la apoya, aunque con 10 muestras no puedo descartarla.
- **El esquema `letra`.** Es muy inestable (de 48 a 164 según el modelo) porque los pliegues dejan fuera grupos enteros de muestras; no lo usé para elegir. En la tercera ronda resultó ser el único esquema que reacciona a las correcciones de extrapolación (E28: de 149.69 a 76.55).
- **Mezclar estereología donde el regresor ya acierta (E29).** En 6.3 y 20 mm empata: la estereología es buena ahí, pero el regresor también.
- **Estereología en HPC_Muenster.** Desde E29 también se aplica a esa muestra, aunque sus piedras no caben en las teselas de 60 mm (la libreta la excluía). El público empeoró (41.17 en E28 → 49.24 en E30) sin efecto en el privado. No lo corregí porque no cambia el lugar y sería ajustar al leaderboard público.
- **Extrapolar a resolución infinita (E34).** Medir a 12, 13 y 14 px/mm y extrapolar es un salto muy largo con puntos muy cercanos; en prueba bajó 0.63 mm hasta 15 puntos en las arenas y el privado empeoró de 22.27 a 25.98.
- **Más peso a la estereología (E35).** Empate en `camara`; en Kaggle, peor (23.90), sobre todo en el público por HPC_Muenster.
- **Medir más superficie.** Usar todas las teselas en vez de 6 casi no cambia el error en entrenamiento (6.3 mm: 6.83 → 6.73), y las fotos de prueba tienen de 1 a 6 teselas, así que el envío habría sido igual. Teselas de 120 o 200 mm tampoco: en las gravas, el error en 20 mm pasa de 11.47 a 11.30 y 11.20, dentro del ruido. No se enviaron.
- **La libreta "GRAI3" (12.17 en el privado).** No la usé: no calcula nada con las fotos, trae las predicciones de prueba ya hechas por un modelo de los organizadores que no es público.

## 5. El modelo final

**E38**. En `camara` es igual a E33 (40.06), el menor de la bitácora, aunque empatado dentro de un error estándar con E16–E37; lo que agrega sobre E33 son tres supuestos sobre la prueba que la validación no puede medir (sección 4). Sus pasos:

1. **Preprocesamiento** ([`src/imagenes.py`](src/imagenes.py)): se detecta la charola por similitud de color en Lab, se recorta con un margen de 3 % y se reescala a 4.5 px/mm con `INTER_AREA`.
2. **Atributos** ([`src/atributos.py`](src/atributos.py), 69 por foto) en unidades físicas: fracción de energía por banda de diferencias de gaussianas (σ = 0.25–16 mm), espectro de potencia radial por bandas de ciclos/mm y su pendiente, desviación estándar local en ventanas de 1–16 mm, estadísticas del gradiente, histogramas LBP (radios 1 y 3 px), propiedades GLCM (distancias 1–8 px) y color en Lab/HSV.
3. **Aumentación** (desde E16): por cada foto de entrenamiento se agrega una copia que simula otra cámara (desenfoque gaussiano o bajar y volver a subir la resolución, al azar; luego balance de blancos por canal, ruido y gamma; función `aumentar` en [`src/imagenes.py`](src/imagenes.py)). Las copias solo entrenan.
4. **Modelo** ([`src/modelos.py`](src/modelos.py)): un renglón por foto, atributos estandarizados → Ridge → logit(F/100) en los 10 primeros puntos → sigmoide → proyección isotónica a curva válida; la curva de una muestra es el promedio de sus fotos.
5. **Ancla de extrapolación** (`ConAncla`): para fotos con textura más gruesa que todas las fotos reales de entrenamiento, mezcla con un modelo de un solo atributo que extrapola en log(d).
6. **Correcciones con estereología** ([`src/estereologia.py`](src/estereologia.py)), sobre la curva ya predicha: mezcla 50/50 en los diámetros que miden ≥ 25 px; mezcla 50/50 de la estereología a ~9 px corregida con una recta; en las muestras que se ven como arena, el % de finos de la única arena limpia de entrenamiento (2.8 %), el punto de 0.2 mm interpolado en log(d), y 6.3 y 20 mm medidos por la estereología (63 mm = 100 %).
7. **Etiquetas de prueba solo tamizadas**: 0 en 0.002, 0.0063 y 0.02 mm para las muestras de prueba.
8. **Hiperparámetros**: alpha ∈ {0.3, 1, 3, 10, 30, 100, 300} elegido por LOSO interno (anidado); con todo el entrenamiento salió alpha = 100 (E16 a E38). Peso de la estereología 0.5: elegido con un barrido en validación (E35). Ancho del ancla 0.5 y umbral 25 px: fijos, tomados de la libreta citada, no ajustados.
9. **Tiempo**: extraer atributos de las 162 fotos ~15 s en 12 hilos de CPU, sin aumentación (una vez, luego queda en caché); estereología ~2 min en entrenamiento y ~12 min en prueba (también en caché); entrenar y predecir < 1 s.

## 6. El resultado

| | |
|---|---|
| Envío final | **E38**. Tiene el menor `camara` de la bitácora (40.06, igual que E33; empatado dentro de un error estándar con E16–E37), y sobre E33 solo agrega supuestos de medición y físicos explicados en la sección 4, no ajustados con el puntaje. |
| Puntuación pública | 44.17 |
| Puntuación privada | 18.92 |
| Lugar equivalente (tabla privada) | 178 de 1 071 equipos (percentil 16.6 %; `python -m src.lugar 18.92467`) |
| Línea base trivial (curva uniforme) en Kaggle | E00: público 125.64, privado 113.41 (lugar 1 057, percentil 98.7 %). En validación `camara` daba 102.02. |

Lugar equivalente de los 17 envíos realizados (tabla privada, 1 071 equipos, menor EMD es mejor):

| Envío | Privado | Lugar | Percentil |
|---|---|---|---|
| E38 | 18.92 | 178 | 16.6 % |
| E37 | 20.08 | 190 | 17.7 % |
| E36 | 20.81 | 195 | 18.2 % |
| E33 | 22.27 | 211 | 19.7 % |
| E35 | 23.90 | 227 | 21.2 % |
| E34 | 25.98 | 242 | 22.6 % |
| E32 | 24.70 | 232 | 21.7 % |
| E31 | 30.43 | 279 | 26.1 % |
| E30 | 44.75 | 433 | 40.4 % |
| E16 | 47.23 | 454 | 42.4 % |
| E28 | 47.23 | 454 | 42.4 % |
| E09 | 47.59 | 456 | 42.6 % |
| E26 | 56.38 | 545 | 50.9 % |
| E02 | 68.94 | 805 | 75.2 % |
| E13 | 76.85 | 949 | 88.6 % |
| E03 | 94.04 | 1044 | 97.5 % |
| E00 | 113.41 | 1057 | 98.7 % |

Nota de honestidad: en la primera ronda, el candidato por validación era E03, que fue el peor en la tabla privada. Después de la segunda ronda, los mejores en `camara` son E26 (40.13) y E16 (40.72), empatados dentro de un error estándar; E16 además fue el mejor en la tabla privada. Si se elige E16 sobre E26, el argumento válido es el empate en validación (y que usa el conjunto completo de atributos, sin quitar nada), no su resultado en Kaggle. Después de la tercera ronda, el menor `camara` es E33 (40.06), y también tiene el menor `letra` de la cadena (69.38), así que la regla de elegir por validación y el leaderboard coinciden. Pero la diferencia en `camara` frente a E16–E32 es menor que un error estándar, y las partes de E33 que más mueven el privado (E31 y E32) no se pueden validar con entrenamiento (sección 4). En la cuarta ronda, los dos cambios que sí se podían validar (E34, E35) empataron en `camara` y salieron peor en Kaggle, como predijo la validación. E36–E38 bajaron el privado a 18.92, pero la validación no los distingue de E33: si se elige E38, el argumento es que son supuestos físicos y de medición explicados de antemano (sección 4), no que mejoraron el leaderboard.

Envío final en Kaggle (E38, pestaña *Submissions*):

![Envío final E38: privado 18.92467, público 44.16998](leaderboard/envio_final.png)

Tabla privada alrededor del lugar equivalente: 18.92 cae entre el lugar 177 (18.84) y el 178 (19.24), así que el lugar equivalente es 178:

![Tabla privada, lugares 173 a 181](leaderboard/tabla.png)

## 7. Qué haría con más tiempo

- **Validar los supuestos de arena** (E31, E32, E37, E38) con más arenas limpias etiquetadas: con una sola (H616) no se puede.
- **Piedras grandes con otro método**: teselas más grandes no ayudaron; segmentar con un modelo como SAM (lo usa la libreta "Fines Question") para medir cantos en HPC_Muenster y HPC_Testfeld Lidl WHV.
- **Embeddings de una CNN preentrenada** (p. ej. DINOv2 o ConvNeXt congelados) con Ridge encima, validados con el mismo esquema de cámara cruzada.
- **Aumentación de cámara más realista**: ya la probé (E16, la única mejora de la segunda ronda), pero con distorsiones genéricas. Con más tiempo, imitaría las cámaras de prueba (iPhone 14 / 16) midiendo su nitidez y su color en las fotos de prueba, sin usar etiquetas.
- **Tratar aparte las muestras fuera de distribución** como HPC_Muenster (sección 4): detectar cuándo una muestra está lejos de todo el entrenamiento y predecir con un modelo más conservador.
- Más envíos para medir mejor la relación validación–leaderboard.

## 8. Autoría y uso de IA

**Autoría:** es un proyecto individual (tabla al inicio).

**Uso de IA (declaración).** Usé **Claude (Anthropic)** como asistente para: proponer la estructura del repositorio y el plan de experimentos; escribir el código de `src/`, las cuatro libretas y el generador de datos sintéticos (`pruebas/`); correr los experimentos con los datos reales y generar los archivos de envío; y redactar este README y una guía de estudio. Las reglas de trabajo (validar por muestra, elegir solo con `camara`, no inventar números, un cambio por experimento) las fijé yo en las instrucciones del proyecto. Yo decidí: la meta de lugar, qué experimentos probar después de cada ronda, cuáles enviar a Kaggle (cada envío se hizo solo con mi aprobación), cuándo detenerse y qué envío declarar como final (E38). Los resultados del README salen de correr el código y de Kaggle; ninguno se escribió a mano.

**Ideas de terceros (citadas):**
- Normalizar todas las fotos a una escala física común y recalcular los px/mm efectivos a partir del tamaño real del archivo; detectar la charola por color en Lab; los valores de respaldo de px/mm por cámara y el patrón de nombres de archivo: libreta pública de Sadam Torres, [Soil PSD – Physics, Not Deep Learning](https://www.kaggle.com/code/sadamtorres/soil-psd-physics-not-deep-learning). Mi implementación es propia y más simple.
- De la misma libreta, en la tercera ronda (E28–E33): el ancla de extrapolación con un solo atributo de escala y cuantiles en log(d); la segmentación de granos por watershed en varias escalas (`src/estereologia.py` es una adaptación de su código, con mis propios nombres y comentarios); el supuesto de 5 % de finos en arenas limpias; y la interpolación del punto de 0.2 mm. Lo propio: la regla de ≥ 25 px por diámetro, la calibración del sesgo a ~9 px con las etiquetas de entrenamiento, excluir las copias aumentadas del ancla y la validación de cada paso con mis esquemas.
- De la versión 6 de la misma libreta ([liga a esa versión](https://www.kaggle.com/code/sadamtorres/soil-psd-physics-not-deep-learning?scriptVersionId=375926127)), en la cuarta ronda (E34, E36–E38): extrapolar la estereología a resolución infinita; poner 0 bajo 0.063 mm en las muestras de prueba; tomar los finos de arena limpia de las etiquetas; y usar la cola gruesa medida en las arenas. Lo propio: implementarlos uno por uno para medir cada paso, y la forma de extrapolar de E34 (tres resoluciones con el mismo diámetro).
- Que las muestras de prueba solo se tamizaron: preprint de los organizadores, Soranzo (2026), GRAI3, SSRN 6361302, figura 5 (lo encontré citado en la libreta anterior; no leí el preprint directamente).

## 9. Cómo reproducirlo

Requisitos: [uv](https://docs.astral.sh/uv/), una cuenta de Kaggle con las reglas de la competencia aceptadas y `~/.kaggle/kaggle.json` (Kaggle → Settings → API → **Create Legacy API Key**; el "Generate New Token" no sirve con `kaggle==1.7.4.5`, que es la versión fijada).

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
