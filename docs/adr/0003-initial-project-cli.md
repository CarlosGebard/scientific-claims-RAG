# ADR 0003: CLI inicial como punto de entrada oficial

## Estado

Aprobado.

## Contexto

El repositorio ya tenia dos flujos operativos:

* baseline sparse local
* indexacion densa de claims hacia Qdrant con `BGE-M3`

Ambos vivian como scripts separados en `ops/scripts/`. Eso hacia mas dificil presentar el proyecto como una sola herramienta de experimentacion y dejaba dos interfaces operativas aisladas.

## Decision

El punto de entrada oficial del repositorio pasa a ser `cli.py`.

La CLI inicial expone:

* `index sparse`
* `index dense`
* `query sparse`
* `eval sparse`

La logica reusable se mueve a `src/` y los scripts legacy que solo duplicaban estos flujos se eliminan.

## Consecuencias

### Positivas

* El repositorio ya tiene una interfaz principal coherente con la vision de `AGENTS.md`.
* La logica deja de vivir solo en scripts y pasa a modulos reutilizables.
* Es mas facil extender despues a dense retrieval, hybrid y artifacts.

### Negativas

* La CLI todavia no cubre toda la arquitectura objetivo.
* El proyecto aun no esta empaquetado como comando instalable del sistema.

## No objetivos

* cerrar la arquitectura final del proyecto
* implementar dense retrieval completo
* agregar observabilidad o reranking en esta entrega

## Siguiente paso natural

Extender la CLI con `query dense` y una ruta de comparacion formal entre sparse y dense.
