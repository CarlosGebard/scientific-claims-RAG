# Runbook: Sparse Retrieval V1

## Objetivo

Levantar un baseline de retrieval sparse claim-centric donde:

* las `claims` son las unidades primarias de retrieval
* las `sections` son unidades de contexto y grounding

La v1 no genera respuesta. Solo:

* construye indice
* recupera resultados
* explica por que recupero esos resultados
* permite evaluacion offline
* preserva evidencia y contexto para expansion post-retrieval

## Estado del proyecto

Este repositorio sigue en etapa experimental:

* no hay una implementacion de produccion
* la arquitectura aun se esta definiendo
* el foco inmediato es retrieval y evaluacion, no respuesta final

Eso hace que esta v1 sea un baseline de aprendizaje y control, no una solucion final.

## Componentes de la v1

### 1. Normalizacion de retrieval units

El flujo sparse transforma cada claim a un documento limpio de retrieval:

* retrieval unit = `claim`
* retrieval text = solo `claim_text`

Cada claim preserva ademas:

* `external_id`
* `paper_id`
* `source_path`
* `source_locator`
* `claim_text`
* `support_section`
* `evidence_span`
* `metadata`

Esto deja el retrieval controlado y la trazabilidad completa desde el resultado hasta el archivo original.

### 2. Context units

Las sections rearmadas de `data/filtered/**/*.final.json` no entran al indice principal.

Se guardan aparte como:

* `context units`
* fuente de grounding
* expansion por `support_section` cuando hay coincidencia con el titulo de seccion

### 3. Indice sparse BM25

El indice:

* tokeniza solo `claim_text`
* calcula `term frequency`
* calcula `document frequency`
* guarda `postings`
* persiste todo en `data/indexes/sparse_retrieval_v1.json`

No depende de Qdrant ni embeddings. El indice principal contiene solo claims.

### 4. Busqueda explicable con grounding

La busqueda devuelve:

* score total
* claim recuperada
* origen del texto
* `claim_text`
* `support_section`
* `evidence_span`
* `context_matches` cuando existe una section vinculable
* terminos que aportaron al score
* contribucion de cada termino

Esto sirve para depurar retrieval, no solo para "ver top-k".

### 5. Evaluacion offline

La evaluacion usa `data/eval/sparse_retrieval_v1_queries.json` y calcula:

* `hit_rate@k`
* `mean_recall@k`
* `mrr@k`

Nota:

* el evaluador actual normaliza IDs legacy a la forma DOI canónica
* si una query historica tiene relevantes de tipo `section`, esos IDs quedan fuera del indice claim-centric

## Comandos

## 1. Ver la ayuda

```bash
./.venv/bin/python cli.py --help
```

## 2. Construir el indice

```bash
./.venv/bin/python cli.py index sparse
```

Resultado esperado:

* se crea `data/indexes/sparse_retrieval_v1.json`
* la salida informa cantidad de documentos, vocabulario y promedio de longitud

## 3. Buscar

```bash
./.venv/bin/python cli.py query sparse \
  --query "mediterranean diet lower risk metabolic syndrome"
```

Que mirar en la salida:

* si recupera la `claim` esperada
* si el `source_locator` coincide con lo esperado
* si aparecen `support_section` y `evidence_span`
* que terminos hicieron match
* cuanto aporto cada termino al score

## 4. Buscar en JSON

```bash
./.venv/bin/python cli.py query sparse \
  --query "sleep extension reduced energy intake overweight adults trial" \
  --json
```

Esto es util si luego quieres comparar resultados entre corridas.

## 5. Evaluar

```bash
./.venv/bin/python cli.py eval sparse
```

## 6. Exportar dataset BEIR

```bash
./.venv/bin/python cli.py eval export-beir \
  --output-dir data/beir/claims_sparse_v1
```

Archivos esperados:

* `corpus.jsonl`
* `queries.jsonl`
* `qrels/test.tsv`

## 7. Evaluar con BEIR

Esto usa la libreria real `beir`, pero mantiene nuestro retriever sparse custom.

```bash
./.venv/bin/python cli.py eval sparse-beir \
  --beir-dir data/beir/claims_sparse_v1 \
  --k-values 1 3 5 10
```

Artefactos esperados:

* JSON de metricas en `artifacts/metrics/`
* rankings por query en `artifacts/runs/`
* failure analysis por query en `artifacts/runs/`

## Como leer esta v1 si vienes por primera vez a RAG

Piensalo en cuatro piezas:

1. Corpus
   Que unidades quieres recuperar.

2. Indice
   Como representas esas unidades para buscarlas.

3. Retriever
   Como comparas query contra corpus.

4. Evaluacion
   Como sabes si mejora o empeora.

En esta v1:

* retrieval units = claims
* context units = sections
* indice = BM25 sparse sobre `claim_text`
* retriever = scoring lexical
* evaluacion = queries con relevancias esperadas

## Limitaciones conocidas

* No captura sinonimos ni equivalencias semanticas.
* El grounding por section depende de match por `support_section`.
* El set de evaluacion inicial viene del baseline mixed y sirve solo como referencia transicional.

## Siguientes pasos recomendados

1. Ampliar el set de consultas de evaluacion.
2. Revisar el dataset de evaluacion para el nuevo esquema claim-centric.
3. Mejorar el linking entre `support_section` y `context units`.
4. Reutilizar la misma normalizacion para agregar retrieval denso despues.
