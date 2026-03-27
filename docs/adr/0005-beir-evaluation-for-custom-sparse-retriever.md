# ADR 0005: Evaluacion BEIR para el retriever sparse custom

## Estado

Aprobado.

## Contexto

El proyecto ya cuenta con:

* un retriever sparse BM25 propio basado en un indice JSON invertido
* un corpus claim-centric
* una evaluacion local minima

Para comparar retrieval de forma seria y reproducible, hace falta una capa de evaluacion compatible con las convenciones de BEIR sin reemplazar el backend de retrieval por otro motor.

## Decision

Se agrega una pipeline de evaluacion basada en la libreria real `beir`, pero el retrieval sigue siendo ejecutado por nuestro retriever sparse custom.

Esto implica:

* exportar un dataset local en formato BEIR (`corpus.jsonl`, `queries.jsonl`, `qrels/test.tsv`)
* adaptar el retriever sparse actual al contrato esperado por BEIR
* usar las utilidades de evaluacion de BEIR para obtener metricas estandar

## Consecuencias

### Positivas

* Las metricas pasan a seguir una convención ampliamente usada en IR.
* El backend de retrieval sigue siendo el del proyecto, no un sustituto externo.
* Queda una base limpia para extender luego a evaluacion dense e hybrid.

### Negativas

* Se agrega una dependencia nueva (`beir`) para la capa de evaluacion.
* La compatibilidad entre dataset local y qrels requiere una capa explicita de normalizacion.

## No objetivos

* reemplazar el retriever sparse
* usar Elasticsearch o Pyserini
* cambiar el retrieval unit principal

## Siguiente paso natural

Ejecutar la validacion end-to-end con la dependencia instalada y luego ampliar el dataset local de evaluacion.
