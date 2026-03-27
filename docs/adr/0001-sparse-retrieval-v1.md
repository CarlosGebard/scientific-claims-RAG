# ADR 0001: Retrieval sparse local como baseline v1

## Estado

Aprobado para la v1 experimental.

## Contexto

El proyecto todavia esta en fase de prototipo y ahora mismo maneja dos tipos de unidades documentales:

* claims estructuradas en `data/claims/*.claims.json`
* documentos rearmados por secciones en `data/filtered/**/*.final.json`

La prioridad actual no es generar respuesta, sino:

* recuperar bien
* poder inspeccionar por que un resultado aparece
* medir de forma offline
* dejar espacio para evolucionar despues a dense o hybrid retrieval

## Decision

La v1 implementa un baseline local de retrieval sparse con BM25, sin dependencias nuevas y sin requerir Qdrant ni modelos de embedding.

La arquitectura separa tres capas conceptuales dentro de una sola CLI:

1. Normalizacion de corpus
   Convierte claims y secciones a una unidad comun recuperable con `external_id`, `unit_type`, `paper_id`, `source_path`, `source_locator`, `text` y `metadata`.

2. Indexacion sparse
   Tokeniza `searchable_text`, calcula frecuencias de termino, document frequency global y postings por termino, y persiste todo en un JSON reproducible.

3. Recuperacion y evaluacion
   Ejecuta scoring BM25, devuelve explicaciones por termino y permite medir `hit_rate@k`, `mean_recall@k` y `mrr@k` sobre un set pequeno de consultas con relevancias.

## Consecuencias

### Positivas

* El baseline es facil de leer, depurar y modificar.
* La trazabilidad queda explicita en IDs, origen del texto y desglose por terminos.
* La evaluacion puede correr offline y sin infraestructura extra.
* La normalizacion comun facilita incorporar luego otros retrievers sobre las mismas unidades.

### Negativas

* BM25 no resuelve sinonimia ni parafrasis semantica.
* El corpus mezcla granularidades distintas y puede requerir calibracion posterior.
* La persistencia en JSON no escala como motor de busqueda productivo.

## No objetivos de esta decision

* generar respuestas
* reranking
* retrieval denso
* retrieval hibrido
* servir consultas por API

## Siguiente paso natural

Cuando la evaluacion sparse sea estable, agregar un segundo retriever sobre la misma normalizacion de corpus y comparar:

* sparse vs dense
* sparse vs hybrid
* claim-only vs mixed corpus
