# ADR 0004: Sparse retrieval claim-centric

## Estado

Aprobado.

## Contexto

La implementacion sparse inicial mezclaba dos tipos de unidades en el mismo indice BM25:

* claims
* secciones rearmadas de papers

La nueva regla arquitectonica del proyecto exige separar retrieval de grounding:

* las claims son las unidades primarias de retrieval
* las sections son unidades de contexto

## Decision

El indice sparse principal se construye solo con claims.

En esta version:

* el texto indexado es solo `claim_text`
* `support_section`, `evidence_span` y la metadata estructurada no forman parte del texto de retrieval
* las sections se cargan aparte como `context units`
* la expansion de contexto intenta enlazar claims con sections mediante `support_section`

## Consecuencias

### Positivas

* El contrato de retrieval queda mas limpio y controlado.
* La salida sigue siendo transparente e inspeccionable.
* Se preserva una ruta clara para grounding sin contaminar el indice principal.

### Negativas

* El recall puede bajar respecto al baseline mixed anterior.
* El linking claim -> section depende de la calidad de `support_section` y de los titulos de seccion.

## No objetivos

* agregar dense retrieval
* agregar hybrid retrieval
* indexar metadata en el texto principal
* mezclar sections en el indice principal

## Siguiente paso natural

Revisar el dataset de evaluacion para el nuevo contrato claim-centric y mejorar la resolucion de contexto cuando `support_section` no coincide exactamente con un titulo de seccion.
