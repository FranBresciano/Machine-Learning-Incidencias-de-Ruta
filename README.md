# Clasificación automática de incidencias viales con Deep Learning

Proyecto de tesis que entrena y compara modelos de visión por computadora (PyTorch) para clasificar automáticamente fotografías de inspecciones viales según el tipo de incidencia detectada — fisuras y baches en calzada/banquina, deterioro de demarcación horizontal, defensas metálicas dañadas, cartelería vertical, obras de arte (puentes/alcantarillas), ocupación de la faja de dominio público, entre otras categorías del sistema de gestión de un corredor vial.

El objetivo es reducir el trabajo manual de clasificar miles de fotos de campo, tomadas durante inspecciones periódicas, en las categorías que exige el sistema de niveles de servicio del corredor.

> **Alcance del proyecto:** este repositorio es un **sub-proyecto** dentro de una tesis más amplia que diseña un **sistema de gestión de incidencias** para un corredor vial (carga, seguimiento y explotación de las incidencias relevadas en las inspecciones). Acá se aborda específicamente el componente de clasificación automática de fotos por deep learning, que **ya está integrado a la aplicación principal** del sistema de gestión. El modelo está en una **fase funcional**: cumple su rol dentro de la app, pero su precisión todavía tiene margen de mejora (ver [Resultados](#resultados)). La integración ya está resuelta del lado de la app — para mejorar el sistema solo hace falta entrenar una versión mejor del modelo acá y reemplazar el checkpoint (`models/best_model_iter2.pth`) del lado de la aplicación.

## Contenido

- [Contexto y problema](#contexto-y-problema)
- [Dataset](#dataset)
- [Pipeline de datos](#pipeline-de-datos)
- [Modelado e iteraciones](#modelado-e-iteraciones)
- [Resultados](#resultados)
- [Stack tecnológico](#stack-tecnológico)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Instalación](#instalación)
- [Uso](#uso)
- [Limitaciones y trabajo futuro](#limitaciones-y-trabajo-futuro)

## Contexto y problema

Las inspecciones de un corredor vial generan un gran volumen de fotografías, cada una asociada a un código de incidencia cargado manualmente en una planilla (`FotosCodigos.xlsx`). Clasificar y validar esas fotos a mano es lento y propenso a error. Este proyecto explora si un clasificador de imágenes puede aprender a reconocer el tipo de incidencia directamente a partir de la foto, como paso hacia la automatización de ese proceso.

Se trata de un problema de **clasificación de imágenes multiclase con fuerte desbalance**: algunas categorías (fisuras y ahuellamiento en calzada) tienen cientos de ejemplos, mientras que otras (accidentes, elementos de encarrilamiento) tienen 1 o 2 fotos en todo el dataset.

## Dataset

- **~4.740 imágenes** recolectadas en campo, organizadas originalmente en **66 clases finas** agrupadas en 15 categorías de incidencia (pavimento, banquina, defensas metálicas, demarcación horizontal, señalización vertical, obras de arte mayor/menor, faja de dominio público, tachas reflectivas, postes kilométricos, ocupación, etc.).
- Fuente: fotos sueltas + una planilla Excel (`FotosCodigos.xlsx`) que asocia cada número de incidencia con su código de categoría. `Scripts/SortFotos.py` cruza ambas fuentes y ordena las fotos en carpetas por clase.
- Fuerte desbalance de clases: la clase más numerosa (`CMA Fis1`, fisuras en calzada de mezcla asfáltica) tiene 601 imágenes; más de una decena de clases tienen menos de 5.
- Split final **70/15/15** (train/val/test) estratificado por clase, con manejo especial para clases muy chicas (`Scripts/split_dataset.py` garantiza al menos 1 imagen en val y test aun en clases con pocos ejemplos).
- Para la segunda iteración de entrenamiento se fusionaron subcategorías redundantes o casi vacías (p. ej. `BTB Des1` + `BTB Des2` → `BTB Des`) para pasar de 31 a **26 clases** y aliviar el desbalance más extremo.

> Nota: las imágenes de entrenamiento/validación y el dataset crudo (`Fotos/Categorias de Incidencias`) no se incluyen en este repositorio por tamaño; sí se incluye el split de **test** (867 imágenes) usado para evaluar los modelos.

## Pipeline de datos

Scripts en `Scripts/`, pensados para correrse en este orden sobre el dataset crudo:

1. **`SortFotos.py`** — cruza `FotosCodigos.xlsx` con las fotos sueltas y las mueve a la carpeta de su clase.
2. **`rename_jfif.py`** — normaliza extensiones `.jfif` a `.jpg`.
3. **`audit.py`** — genera `audit_report.txt`: conteo de imágenes por clase, duplicados exactos (hash MD5), archivos corruptos y carpetas con problemas de encoding (tildes/ñ).
4. **`fix_duplicates.py`** — arma un plan de borrado de duplicados (dentro de una misma clase y cruzados entre clases) y corrige nombres de carpetas, con confirmación manual antes de ejecutar.
5. **`Balance.py`** — genera `Balance.txt` con el conteo de fotos por categoría/subcategoría, para detectar el desbalance antes de entrenar.
6. **`split_dataset.py`** — separa el dataset limpio en `train/`, `val/` y `test/` (70/15/15).
7. **`merge_clases.py`** — fusiona subclases redundantes o con muy pocos ejemplos (usado antes de la iteración 2).

## Modelado e iteraciones

Todos los entrenamientos usan **transfer learning en dos fases** (backbone congelado → fine-tuning de las últimas capas), *class-weighted loss* para compensar el desbalance, *early stopping* y `ReduceLROnPlateau`. Evaluación final siempre sobre el mismo set de test fijo (867 imágenes, nunca visto en entrenamiento).

| Iteración | Notebook / script | Modelo | Resolución | Clases | Novedades |
|---|---|---|---|---|---|
| Baseline | `01_baseline_training.ipynb` | EfficientNet-B0 (+ comparación con MobileNetV3-Small) | 224px | 31 | Primer entrenamiento, augmentation básica con `torchvision.transforms` |
| Iteración 1 | `02_iteracion1_training.ipynb`, `Scripts/Training/train_iter1.py` | EfficientNet-B0 | 224px | 31 | Augmentation más agresiva con **Albumentations**, entrenamiento en 2 fases |
| Iteración 2 | `Scripts/Training/train_iter2.py` | **EfficientNet-V2-S** | 384px | 26 (fusionadas) | Backbone más grande + mayor resolución, fusión de clases redundantes |

Evaluación reproducible con `Scripts/Training/evaluar_test.py`, que carga un checkpoint y corre el set de test fijo generando reporte de clasificación y matriz de confusión.

## Resultados

| Modelo | Val Acc | Test Acc |
|---|---|---|
| MobileNetV3-Small (baseline) | 48.10% | 44.75% |
| EfficientNet-B0 (baseline) | 50.29% | 48.10% |
| EfficientNet-B0 + Albumentations + 2 fases (iter. 1) | 41.41% | *(no evaluado en test, la validación empeoró frente al baseline)* |
| **EfficientNet-V2-S 384px, 26 clases (iter. 2)** | **50.87%** | **50.87%** |

La iteración 2 fue la que mejor generalizó, superando al baseline en ~2.8 puntos de test accuracy. Las clases con más soporte (`BTB Des`, `CMA Fis`, `OAM Otr1`, `ODR Obs`) alcanzan F1 entre 0.6 y 0.9; las clases con pocos ejemplos (`BMA`, `BTB`, `BTB Bac`, `CMA Des`, `ODR`) tienen recall y F1 cercanos a 0, reflejando el techo que impone el desbalance del dataset. Curvas de entrenamiento y matrices de confusión están en `Results/`.

## Stack tecnológico

- **Python 3**, **PyTorch** + **torchvision** (EfficientNet-B0, EfficientNet-V2-S, MobileNetV3-Small preentrenados en ImageNet)
- **Albumentations** para data augmentation (flip, rotación, distorsión, jitter de color, ruido)
- **scikit-learn** (`classification_report`, `confusion_matrix`)
- **pandas** (cruce con la planilla de incidencias)
- **matplotlib / seaborn** (curvas de entrenamiento, matrices de confusión)
- **Jupyter Notebook** para los entrenamientos exploratorios

## Estructura del repositorio

```
ML-Tesis/
├── 01_baseline_training.ipynb      # Baseline: EfficientNet-B0 vs MobileNetV3-Small
├── 02_iteracion1_training.ipynb    # Iteración 1: Albumentations + 2 fases
├── FotosCodigos.xlsx               # Planilla incidencia → categoría
├── Balance.txt                     # Conteo de fotos por categoría/subcategoría
├── folder_structure.txt            # Árbol de carpetas del dataset crudo
├── duplicates_plan.txt / duplicates_log.txt   # Plan y log de limpieza de duplicados
├── Scripts/
│   ├── SortFotos.py                # Ordena fotos sueltas por código de incidencia
│   ├── rename_jfif.py              # Normaliza extensiones .jfif → .jpg
│   ├── audit.py                    # Auditoría del dataset (duplicados, corruptos, encoding)
│   ├── fix_duplicates.py           # Limpieza de duplicados con plan revisable
│   ├── Balance.py                  # Análisis de balance de clases
│   ├── split_dataset.py            # Split train/val/test estratificado
│   ├── merge_clases.py             # Fusión de subclases redundantes
│   └── Training/
│       ├── train_iter1.py
│       ├── train_iter2.py
│       └── evaluar_test.py         # Evaluación sobre el set de test fijo
├── Fotos/test/                     # Split de test (867 imágenes, 26 clases)
├── Results/                        # Métricas, curvas y matrices de confusión por iteración
└── models/
    ├── best_model_iter2.pth        # Único checkpoint versionado: el mejor modelo (iteración 2)
    └── iter2_results.json          # Historial de entrenamiento del mejor modelo
```

Los checkpoints de iteraciones anteriores (baseline, MobileNetV3, iteración 1) no se versionan; solo se conserva el modelo final con mejor desempeño.

## Instalación

```bash
conda create -n ml-tesis python=3.11
conda activate ml-tesis
pip install torch torchvision albumentations scikit-learn pandas matplotlib seaborn openpyxl jupyter
```

Se recomienda GPU con CUDA para entrenar (los scripts detectan automáticamente `cuda` vs `cpu`).

## Uso

Los scripts asumen que se ejecutan desde la raíz del repositorio y esperan el dataset crudo en `Fotos/Categorias de Incidencias` (no incluido en este repo).

**1. Preparar el dataset** (solo si se parte de fotos crudas nuevas):

```bash
python Scripts/SortFotos.py
python Scripts/rename_jfif.py
python Scripts/audit.py
python Scripts/fix_duplicates.py     # pide confirmación antes de borrar
python Scripts/Balance.py
python Scripts/split_dataset.py
python Scripts/merge_clases.py       # opcional, para reducir a 26 clases
```

**2. Entrenar:**

```bash
python Scripts/Training/train_iter2.py
```

(o abrir `01_baseline_training.ipynb` / `02_iteracion1_training.ipynb` en Jupyter para las iteraciones exploratorias)

**3. Evaluar un checkpoint sobre el set de test fijo:**

```bash
python Scripts/Training/evaluar_test.py \
    --modelo efficientnet_v2_s \
    --checkpoint best_model_iter2.pth \
    --img_size 384 \
    --num_classes 26 \
    --out iter2_test_results.json
```

## Limitaciones y trabajo futuro

- **Estado actual: integrado y funcional, con margen de mejora.** El modelo ya está integrado en la aplicación principal del sistema de gestión de incidencias; del lado de la app no hace falta ningún cambio de integración para mejorar el sistema, solo reemplazar el checkpoint por una versión mejor entrenada.
- El dataset es chico y muy desbalanceado: varias clases tienen menos de 5 ejemplos en total, lo que limita el techo de accuracy alcanzable (~51%) y hace que el modelo prácticamente no aprenda esas clases minoritarias.
- Próximas iteraciones de entrenamiento (este repo): sumar más fotos (sobre todo en las clases minoritarias), probar *focal loss* u *oversampling*, agrupar aún más las clases muy chicas o menos críticas, probar arquitecturas más grandes (ConvNeXt, ViT) y validar con test-time augmentation. Cada mejora se traduce simplemente en un nuevo `best_model_*.pth` para reemplazar en la app.
