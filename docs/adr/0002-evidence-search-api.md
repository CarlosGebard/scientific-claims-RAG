# ADR 0002: API privada autenticada para búsqueda de evidencia

## Status

Accepted.

## Decision

`victus-rag` expone `POST /v1/evidence/search` para recuperar CanonicalEvidence.
El endpoint sólo opera en red privada y exige `Authorization: Bearer <RAG_API_TOKEN>`.
El servicio genera embeddings de query, aplica filtros de dominio permitidos y consulta
Qdrant; `victus-agent` es responsable de la síntesis y respuesta final.

## Consequences

El API no devuelve vectores ni secretos y no contiene lógica de generación. La
colección de evidencia se mantiene separada de claims. Fallos de Qdrant o del
proveedor de embeddings se comunican como indisponibilidad de retrieval.
