# CHANGELOG.md

## 2026-03-27

### Dense retrieval v1

* Se agrego `src/retrieval/dense.py` para consultar Qdrant usando embeddings `BGE-M3`.
* Se extendio la CLI con `query dense`, `eval dense` y `eval dense-beir`.
* Se ajusto la indexacion dense para guardar `external_id`, `paper_id`, `source_path` y `source_locator` en el payload de Qdrant.
* Se unifico la evaluacion offline para poder medir sparse y dense con el mismo esquema.
* Se agrego un adaptador BEIR para dense retrieval sobre Qdrant.

### README inicial

* Se agrego `README.md` con una introduccion digerible del proyecto, setup rapido, comandos principales y limitaciones actuales.

## 2026-03-26

### CLI inicial del proyecto

* Se agrego `cli.py` como punto de entrada principal del repositorio.
* Se movio la logica operativa a `src/` con modulos para indexing, retrieval y evaluation.
* Se agrego `docs/adr/0003-initial-project-cli.md` para registrar la decision de usar una CLI unificada como interfaz oficial.
* Se actualizaron los runbooks para usar la nueva CLI.
* Se dejaron obsoletos los scripts legacy equivalentes en `ops/scripts/`.

### Refactor sparse claim-centric

* Se refactorizo `src/retrieval/sparse.py` para construir el indice principal solo con claims.
* `claim_text` paso a ser el unico texto de retrieval sparse.
* Las sections dejaron de mezclarse en el indice principal y pasaron a preservarse como `context units`.
* Se agrego grounding post-retrieval con `support_section`, `evidence_span` y `context_matches`.
* Se agrego `docs/adr/0004-claim-centric-sparse-retrieval.md`.
* Se normalizaron IDs legacy del dataset de evaluacion a la forma DOI canonica.

### Evaluacion BEIR real

* Se agregaron `src/eval/schemas.py`, `src/eval/beir_dataset.py`, `src/eval/beir_adapter.py`, `src/eval/beir_runner.py` y `src/eval/reporting.py`.
* Se agregaron los comandos `cli.py eval export-beir` y `cli.py eval sparse-beir`.
* Se agrego export local a formato BEIR con `corpus.jsonl`, `queries.jsonl` y `qrels/test.tsv`.
* Se agrego un adaptador para evaluar el sparse retriever custom con la libreria real `beir`.
* Se agrego `docs/adr/0005-beir-evaluation-for-custom-sparse-retriever.md`.

### Normalizacion de nombres por DOI

* Se agrego `ops/scripts/normalize_doi_filenames.py` para normalizar nombres legacy con hash a nombres canónicos basados en DOI.
* `data/claims` y `data/filtered` activos quedaron normalizados a nombres DOI.
* Los archivos legacy conflictivos fueron preservados en `data/_legacy_hashed_names/`.
* Se regeneraron `data/claims.csv`, `data/indexes/sparse_retrieval_v1.json` y `data/beir/claims_sparse_v1/` para reflejar las rutas nuevas.

### Menu interactivo en CLI

* `cli.py` ahora muestra una tabla numerada de opciones si se ejecuta sin argumentos.
* El menu interactivo pide inputs mínimos y ejecuta la acción elegida usando la misma CLI existente.

### Export de claims a CSV

* Se agrego el comando `./.venv/bin/python cli.py export claims-csv`.
* El export genera `data/claims.csv` con columnas `doi` y `claim_text`.

### Estado documental y decision de embeddings

* Se agrego `info.md` con el mapa resumido del repositorio, tareas pendientes y estado real del proyecto.
* Se creo `PLANS.md` para registrar el plan actual, validaciones y riesgos de la documentacion base.
* Se agrego `docs/adr/0002-bge-m3-as-dense-embedder.md` para formalizar `BGE-M3` como embedder denso base.

### Dependencias del proyecto

* Se agrego `requirements.txt` con las dependencias Python actualmente usadas por los scripts del repositorio.

## 2026-03-24

### Retrieval sparse v1

* Se actualizo `PLANS.md` para reflejar una v1 basada en retrieval sparse, trazabilidad, evaluacion y arquitectura extensible.
* Se agrego `ops/scripts/sparse_retrieval_v1.py` con una CLI para:
  * normalizar `claims` y `sections` a una unidad comun recuperable
  * construir un indice sparse BM25 persistido en JSON
  * ejecutar busquedas con explicacion por termino
  * correr una evaluacion offline simple
* Se agrego `data/eval/sparse_retrieval_v1_queries.json` con consultas y relevancias iniciales para bootstrap de evaluacion.
* Se agrego `docs/adr/0001-sparse-retrieval-v1.md` para registrar la decision de usar un baseline sparse local como primera arquitectura de retrieval.
* Se agrego `docs/runbooks/sparse-retrieval-v1.md` con el flujo operativo y una guia introductoria del baseline.

## 2026-03-19

### Documentacion del proyecto

* Se tradujo `AGENTS.md` al espanol.
* Se explicito en `AGENTS.md` que el embedding base debe usar `claim_text` desde `claims/*.json`.
* Se agregaron referencias operativas actuales para BGE-M3 en `AGENTS.md`.

### Flujo minimo BGE-M3 -> Qdrant

* Se agrego el plan de trabajo en `PLANS.md`.
* Se creo `ops/scripts/index_claims_qdrant.py` para leer claims, generar embeddings con BGE-M3 y hacer upsert en Qdrant.
* Se creo `docs/runbooks/minimal-qdrant-bge-m3.md` con ejecucion paso a paso.

### Validaciones y endurecimiento del script

* Se elimino el fallback de backend en `ops/scripts/index_claims_qdrant.py` y se reemplazo por fail fast con error explicito.
* Se agrego validacion temprana de compatibilidad para `transformers`, fallando de inmediato si detecta `5.x`.
* Se confirmo localmente que el entorno actual usa `FlagEmbedding 1.3.5` y `transformers 5.3.0`, combinacion que impide cargar `BGEM3FlagModel`.
* Se ajusto el entorno Python instalando `transformers 4.57.6`, con lo que `FlagEmbedding` paso a importar correctamente.
* Se valido conectividad con Qdrant y la indexacion de prueba dejo creada la coleccion `claims_bge_m3` con 5 puntos.
* Se ejecuto una validacion minima end-to-end con `1` claim, obteniendo `vector_size = 1024` y `collection_count = 1`.
* Se ejecuto la carga completa de `24` claims hacia Qdrant, dejando `claims_bge_m3` con `24` puntos indexados usando `FlagEmbedding`.

### Reglas de trabajo

* Se agrego a `AGENTS.md` la regla general de registrar cambios relevantes en `CHANGELOG.md`.
