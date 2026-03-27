# info.md

## Objetivo del repositorio

Este repositorio busca convertirse en una plataforma de experimentacion para retrieval en sistemas RAG, con foco en evaluacion IR, trazabilidad y observabilidad. Hoy el estado real es mas acotado: existe un baseline sparse claim-centric funcional y un flujo minimo de indexacion densa hacia Qdrant usando `BGE-M3`.

## Decision actual de embeddings

El embedder denso elegido para este proyecto es `BAAI/bge-m3`.

Motivo resumido:

* unifica el camino dense del proyecto alrededor de un solo modelo base
* ya existe una CLI operativa que lo usa para indexar `claim_text` en Qdrant
* mantiene coherencia con el runbook `docs/runbooks/minimal-qdrant-bge-m3.md`

## Estado actual del proyecto

Estado general: experimental, en fase de baseline y aprendizaje.

Implementado hoy:

* baseline sparse BM25 claim-centric
* indice principal construido solo con `claims`
* `claim_text` como unico texto de retrieval en sparse v1
* `sections` preservadas como contexto para grounding post-retrieval
* data activa normalizada con nombres canónicos basados en DOI
* evaluacion offline simple con `hit_rate@k`, `mean_recall@k` y `mrr@k`
* export local de datasets en formato BEIR
* pipeline BEIR para evaluar el sparse retriever custom
* indexacion minima de claims a Qdrant con embeddings densos `BGE-M3`
* CLI inicial funcional con comandos `index`, `query` y `eval`
* documentacion operativa inicial y ADR de retrieval sparse

No implementado todavia:

* retrieval denso end-to-end
* retrieval hibrido
* reranking
* observabilidad con OpenTelemetry y Phoenix
* suite completa de metricas IR exigidas por `AGENTS.md`

## Evidencia validada en esta revision

Validaciones ejecutadas:

* `./.venv/bin/python cli.py --help`
* `./.venv/bin/python cli.py index sparse`
* `./.venv/bin/python cli.py query sparse --query "sleep extension reduced energy intake overweight adults trial" --top-k 3 --json`
* `./.venv/bin/python cli.py eval sparse`
* `./.venv/bin/python cli.py index dense --help`
* `./.venv/bin/python cli.py eval export-beir --output-dir data/beir/claims_sparse_v1`

Resultado observado:

* el indice sparse se reconstruye correctamente en `data/indexes/sparse_retrieval_v1.json`
* el indice sparse actual contiene `50` retrieval units y todas son `claim`
* el indice preserva `22` context units separadas para grounding
* el set de evaluacion actual tiene `5` queries
* metricas offline actuales del modo claim-centric: `hit_rate@5 = 0.8`, `mean_recall@5 = 0.733333`, `mrr@5 = 0.6`
* `data/claims` y `data/filtered` activos quedaron normalizados a DOI; los legacy conflictivos fueron archivados en `data/_legacy_hashed_names`

## Tareas del proyecto

### Completadas

* `Sparse Retrieval V1`: baseline BM25 local con trazabilidad y explicacion por termino.
* `Sparse Retrieval Claim-Centric Refactor`: claims como retrieval units y sections como context units.
* `Offline Evaluation V1`: set inicial de queries con metricas base.
* `BEIR Dataset Export`: export de `corpus.jsonl`, `queries.jsonl` y `qrels/test.tsv` a partir del corpus local.
* `BEIR Sparse Evaluation`: adaptador y runner para evaluar el retriever sparse custom con metricas BEIR.
* `DOI Filename Normalization`: script y corrida para dejar la data activa con nombres DOI canónicos.
* `Dense Indexing Seed`: indexacion de `claim_text` a Qdrant usando `BGE-M3`.
* `Initial Project CLI`: entrada unificada para `index`, `query` y `eval`.
* `Documentacion Operativa Inicial`: runbooks y ADR inicial de sparse retrieval.

### En progreso

* `Dense Track Definition`: bajar la decision `BGE-M3` a una implementacion de retrieval denso y comparacion formal.

### Pendientes inmediatas

* `Dense Retrieval V1`: consultar Qdrant y recuperar claims por embedding denso.
* `Metricas IR ampliadas`: `precision@k`, `recall@k`, `MAP`, `nDCG@k`, `R-Precision`, cobertura y average rank.
* `BEIR Validation`: correr validacion end-to-end de la evaluacion BEIR una vez instalada la dependencia.
* `CLI del proyecto`: ampliar la CLI actual con retrieval denso, hybrid y export de artifacts.

### Pendientes de la arquitectura objetivo

* `Hybrid Retrieval`
* `Reranking`
* `Observabilidad con OpenTelemetry + Phoenix`
* `Artifacts de runs y metricas reproducibles`

## Mapa resumido del repositorio

### Raiz

* `AGENTS.md`: define la vision del proyecto, alcance funcional, orden estricto de implementacion y filosofia de evaluacion IR.
* `CHANGELOG.md`: historial manual de cambios relevantes del repositorio.
* `cli.py`: punto de entrada principal de la CLI del proyecto.
* `docker-compose.yml`: levanta una instancia local de Qdrant para pruebas de indexacion y retrieval.
* `pyrightconfig.json`: configuracion minima de chequeo estatico para Python.
* `requirements.txt`: dependencias Python actualmente usadas por los scripts.
* `PLANS.md`: plan operativo y de documentacion vigente.
* `info.md`: mapa resumido del repositorio, backlog y estado actual del proyecto.

### `docs/adr/`

* `docs/adr/0001-sparse-retrieval-v1.md`: decision de usar un baseline sparse local BM25 como primera arquitectura de retrieval.
* `docs/adr/0002-bge-m3-as-dense-embedder.md`: decision de fijar `BGE-M3` como embedder denso base del proyecto.
* `docs/adr/0003-initial-project-cli.md`: decision de mover la operacion principal del repo a una CLI inicial unificada.
* `docs/adr/0004-claim-centric-sparse-retrieval.md`: decision de convertir sparse retrieval a una arquitectura claim-centric con grounding separado.
* `docs/adr/0005-beir-evaluation-for-custom-sparse-retriever.md`: decision de usar BEIR real para evaluar el retriever sparse custom.

### `docs/runbooks/`

* `docs/runbooks/minimal-qdrant-bge-m3.md`: guia operativa minima para indexar claims en Qdrant con `BGE-M3`.
* `docs/runbooks/sparse-retrieval-v1.md`: runbook del baseline sparse, sus comandos, limitaciones y forma de evaluarlo.

### `src/`

* `src/config.py`: concentra rutas y constantes por defecto de la CLI.
* `src/cli.py`: define el parser principal y enruta comandos `index`, `query` y `eval`.

### `src/indexing/`

* `src/indexing/embedder.py`: carga `BGE-M3`, valida compatibilidad de `transformers` y expone el backend de embedding.
* `src/indexing/upsert.py`: lee claims, genera vectores densos y hace upsert en Qdrant.

### `src/retrieval/`

* `src/retrieval/sparse.py`: normaliza corpus, construye el indice BM25 y ejecuta busquedas sparse explicables.
  El indice principal usa solo `claim_text`; el grounding usa `support_section`, `evidence_span` y `contexts`.

### `src/eval/`

* `src/eval/schemas.py`: schema interno de ejemplos de evaluacion y normalizacion de IDs.
* `src/eval/beir_dataset.py`: exporta datasets locales al formato esperado por BEIR.
* `src/eval/beir_adapter.py`: adapta el sparse retriever custom al contrato de BEIR.
* `src/eval/beir_runner.py`: orquesta la evaluacion BEIR real y guarda artefactos.
* `src/eval/reporting.py`: escribe metricas, rankings y failure analysis.
* `src/eval/runner.py`: corre la evaluacion offline local previa y presenta metricas por consulta.

### `data/claims/`

* Contiene archivos canónicos `doi-*.claims.json` y algunos legacy con hash.
* La data activa ya quedó normalizada a `doi-*.claims.json`.
* `claim_text` es el unico campo indexado para retrieval sparse.
* `support_section`, `evidence_span` y el resto de la metadata se preservan para grounding.

### `data/filtered/`

* Contiene secciones finales por paper para grounding.
* La data activa ya quedó normalizada a directorios y archivos basados en DOI.
* Ya no se mezclan en el indice sparse principal.
* Se usan como `context units` para expandir un claim recuperado cuando hay match por `support_section`.

### `data/_legacy_hashed_names/`

* Conserva archivos legacy con hash que chocaban con una versión DOI diferente y no se debían perder.

### `data/eval/`

* `data/eval/sparse_retrieval_v1_queries.json`: dataset de evaluacion offline para el baseline sparse.

### `data/beir/`

* Contiene exports locales en formato BEIR para evaluar el retriever sparse del proyecto.

### `data/indexes/`

* `data/indexes/sparse_retrieval_v1.json`: indice BM25 claim-centric persistido en JSON; contiene `claims` y un bloque separado de `contexts`.

## Lectura rapida de la situacion

Si abres este repo hoy, el orden practico para entenderlo es:

1. `AGENTS.md`
2. `info.md`
3. `docs/adr/0005-beir-evaluation-for-custom-sparse-retriever.md`
4. `docs/runbooks/sparse-retrieval-v1.md`
5. `cli.py`
6. `docs/runbooks/minimal-qdrant-bge-m3.md`
7. `src/indexing/upsert.py`

## Resumen ejecutivo

El repo todavia no es la plataforma completa descrita en `AGENTS.md`. Hoy es una base experimental valida con:

* sparse retrieval claim-centric funcional
* evaluacion offline minima
* un flujo inicial de embeddings densos con `BGE-M3`
* una CLI inicial unificada para operar estos flujos

La siguiente entrega tecnica razonable es implementar `Dense Retrieval V1` reutilizando `BGE-M3` y compararlo formalmente contra el baseline sparse actual.
