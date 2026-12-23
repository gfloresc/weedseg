# Datos

No hay datos en git. Raíz: `$DATA_ROOT` (por omisión `~/datasets`).

## CropAndWeed (fase 1)

Steininger et al., "The CropAndWeed Dataset: a Multi-Modal Learning Approach for Efficient Crop and Weed
Manipulation", WACV 2023, pp. 3729-3738. Repositorio: https://github.com/cropandweed/cropandweed-dataset
(revisado el 2026-10-29).

### Licencia

AIT Austrian Institute of Technology GmbH. Texto completo en `$DATA_ROOT/cropandweed/data/LICENCE.txt`
(idéntico al `LICENCE` del repositorio). Resumen:

- Uso **no comercial** (investigación, docencia, publicaciones, experimentación personal), para entidades
  académicas y no académicas.
- Citar la publicación preferida (WACV 2023, BibTeX abajo).
- **No redistribuir** el dataset ni versiones modificadas. Se permiten obras derivadas abstractas (modelos
  entrenados, anotaciones adicionales que no incluyan sus datos y no permitan reconstruirlos).
- Sin garantía ("AS IS").
- Nota: el texto de la licencia dice "include a reference to the Apron Dataset"; parece un error de copia de otra
  licencia de AIT. Se interpreta como citar CropAndWeed.

Consecuencias para este repo: no se suben imágenes, máscaras ni `params/`. Los splits (`splits/`) solo listan
nombres de archivo. El índice derivado (`index.csv`) vive en `$DATA_ROOT`, no en git. Los pesos entrenados sí se
pueden compartir.

### Descarga

El script oficial `cnw/setup.py` descarga cinco tar desde `https://vitro-testing.com/wp-content/uploads/2022/12/`
y los extrae con `tarfile` sin reanudación. Con la red inestable se descargaron a mano con `curl -C -`
(mismos archivos, mismas URL):

| Archivo | Bytes |
|---|---|
| `cropandweed_annotations.tar` | 110 620 672 |
| `cropandweed_images1of4.tar` | 2 980 931 072 |
| `cropandweed_images2of4.tar` | 2 998 541 312 |
| `cropandweed_images3of4.tar` | 2 579 559 424 |
| `cropandweed_images4of4.tar` | 2 800 501 760 |

```bash
mkdir -p $DATA_ROOT/cropandweed/{archives,data} && cd $DATA_ROOT/cropandweed/archives
for f in cropandweed_annotations cropandweed_images{1..4}of4; do
  curl -C - --retry 5 -O https://vitro-testing.com/wp-content/uploads/2022/12/$f.tar
  tar xf $f.tar -C ../data
done
git clone --depth 1 https://github.com/cropandweed/cropandweed-dataset.git $DATA_ROOT/cropandweed/repo
python scripts/make_cnw_splits.py   # escribe $DATA_ROOT/cropandweed/index.csv (los splits ya están en git)
```

No se ejecuta `map_dataset.py`: el mapeo a T2/T3 se hace al vuelo con una LUT (`weedseg/datasets/labels.py`)
sobre `labelIds/CropAndWeed`.

Estructura resultante en `$DATA_ROOT/cropandweed/data/`:

```
images/<nombre>.jpg                 1920×1088 RGB (todas las imágenes anotadas tienen ese tamaño)
labelIds/CropAndWeed/<nombre>.png   máscara con los IDs originales (0 suelo, 1-99 especies, 255 Vegetation)
bboxes/<nombre>.csv                 Left,Top,Right,Bottom,LabelID,StemX,StemY
params/<nombre>.csv                 moisture,soil,lighting,separability
```

Nombre de archivo: `{ave|vwg}-SSSS-IIII`. `ave` = Application Set (campos comerciales), `vwg` = Experimental Set
(parcelas cultivadas por AIT); `SSSS` = sesión de captura; `IIII` = imagen. 8034 imágenes, 929 sesiones.

### Splits oficiales

**No hay splits oficiales publicados.** El paper usa un split aleatorio 70:15:15 "constante" para todos sus
experimentos, pero no se distribuyen las listas ni la semilla. Por eso los splits de este proyecto se generan
una vez con `scripts/make_cnw_splits.py` y se versionan en `splits/cropandweed_maize/` (ver su README).

### Metadatos por imagen

| Metadato | Disponible | Detalle |
|---|---|---|
| Ubicación | Parcial | No hay GPS ni nombre de sitio en los datos publicados (el paper dice que existen, pero no se liberan). Proxys: **sesión** (`SSSS`, "un sitio agrícola único o una parcela experimental en un momento dado") y **tipo de sitio** (`ave` comercial vs `vwg` experimental). |
| Fecha | No | Sin timestamps. Solo se sabe que se capturó entre marzo y julio durante cuatro años. La sesión mezcla sitio y fecha. |
| Clima / iluminación | Sí | `lighting`: 0 soleado (sombras duras), 1 difuso. `moisture` del suelo: 0 seco, 1 medio, 2 húmedo. Asignados por sesión (7 de 168 sesiones con maíz tienen `lighting` mixto). |
| Suelo | Sí | `soil`: 0 fino, 1 medio, 2 grueso. Casi todo es 0 (1820/1836 en maíz): no sirve como eje. |
| Separabilidad | Sí | `separability`: 0 fácil, 1 media, 2 difícil (solapamiento de plantas). |
| Distancia / altura de cámara | No varía | Cámara réflex full-frame, 50 mm, cenital manual a **~1.1 m** en todas las imágenes. No hay eje de distancia en la fase 1. |
| Estadio fenológico | Sí (en etiqueta) | El maíz tiene IDs 2-6 por estadio (2, 4, 6, 8 hojas, máx.). |

**Ejes de generalización evaluables en la fase 1:** sesión (sitio+fecha juntos), tipo de sitio
(experimental → comercial) e iluminación (soleado ↔ difuso). Leave-one-field-out estricto y distancia de cámara
quedan para trabajo futuro.

### Tratamientos

Mapeo en `weedseg/datasets/labels.py`. Solo se usan las imágenes con al menos un píxel de maíz
(1836 imágenes, 168 sesiones: 929 `ave` / 907 `vwg`).

| Tratamiento | Clases | IDs CropAndWeed |
|---|---|---|
| T2 | soil / crop / weed | 0 / 1-6 (maíz) / NLW ∪ BLW |
| T3 | soil / crop / NLW / BLW | 0 / 1-6 / NLW / BLW |

- **NLW** (monocot, todas Poaceae): 31 Echinochloa crus-galli, 48 Poa, 62 Digitaria sanguinalis, 65 Poa annua,
  68 Poa trivialis, 69 Setaria viridis, 74 Hordeum murinum, 75 Festuca myuros, 81 Bromus hordeaceus,
  84 Avena fatua, 86 Bromus secalinus. Es el grupo "Grasses" de la variante Fine24 de los autores.
- **BLW** (dicot): el resto de malezas de la variante CropsOrWeed9 de los autores, más las dicotiledóneas raras que
  esa variante deja fuera (40, 43, 46, 53, 55, 73, 82, 90, 95, 97, 99).
- **Ignorado (255)** en pérdida y métricas: otros cultivos (remolacha, soya, girasol, etc.; 83 de las 1836
  imágenes), cola de caballo (98, ni monocot ni dicot) y `Vegetation` (255: instancias diminutas, ambiguas o
  excluidas por los autores).

Distribución de píxeles en las 1836 imágenes con maíz: suelo 97.29%, maíz 1.95%, NLW 0.098%, BLW 0.547%,
ignorado 0.11%. NLW aparece en 818 imágenes y BLW en 889. El desbalance es extremo, sobre todo para NLW.

### Cita

```bibtex
@InProceedings{Steininger_2023_WACV,
  author    = {Steininger, Daniel and Trondl, Andreas and Croonen, Gerardus and Simon, Julia and Widhalm, Verena},
  title     = {The CropAndWeed Dataset: A Multi-Modal Learning Approach for Efficient Crop and Weed Manipulation},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  month     = {January},
  year      = {2023},
  pages     = {3729-3738}
}
```
