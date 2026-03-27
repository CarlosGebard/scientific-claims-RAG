# ADR 0002: BGE-M3 como embedder denso base

## Estado

Aprobado para la linea dense del proyecto.

## Contexto

El repositorio ya contiene un flujo minimo de indexacion de claims hacia Qdrant expuesto por `cli.py index dense`. Ese flujo usa `BAAI/bge-m3` a traves de `FlagEmbedding` para convertir `claim_text` en vectores densos.

La arquitectura objetivo del proyecto incluye retrieval denso, retrieval hibrido y comparacion rigurosa entre estrategias. Para evitar dispersion temprana, el camino dense necesita una eleccion explicita de modelo base.

## Decision

El embedder denso base del proyecto sera `BAAI/bge-m3`.

En la etapa actual esto implica:

* usar `claim_text` como campo principal de embedding en el flujo inicial
* mantener Qdrant como destino del almacenamiento vectorial
* construir las siguientes piezas dense del proyecto sobre esta misma eleccion, salvo nueva ADR

## Consecuencias

### Positivas

* Se elimina ambiguedad sobre el modelo denso de referencia.
* La documentacion, los scripts y los futuros experimentos dense quedan alineados.
* Facilita comparaciones posteriores entre sparse, dense e hybrid sobre una base consistente.

### Negativas

* La decision puede condicionar benchmarks tempranos a un solo modelo.
* Todavia no existe retrieval denso end-to-end, por lo que la eleccion queda adelantada a la implementacion completa.

## No objetivos

* definir aun el reranker
* definir aun la estrategia hybrid
* cerrar la politica final de chunking
* fijar el esquema completo de named vectors en Qdrant

## Siguiente paso natural

Implementar `Dense Retrieval V1` sobre Qdrant usando la misma eleccion de `BGE-M3` y medirlo contra el baseline sparse actual.
