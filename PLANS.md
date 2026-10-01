# Plan: reducir imagen productiva de victus-rag

## Task classification

Bugfix, CI/CD, infra, and dependency packaging.

## Goal

Evitar que la imagen productiva `victus-rag` arrastre Torch/CUDA/NVIDIA cuando
sólo ejecuta `serve evidence` con Hugging Face Inference HTTP.

## Scope

- Mover dependencias pesadas de evaluación/local embeddings a extras opcionales.
- Excluir artefactos locales del contexto Docker.
- Mantener el runtime productivo con FastAPI, Qdrant, Hugging Face, telemetry y
  clientes HTTP.

## Validation

- `uv lock`
- `uv run python -m compileall src tests`
- `uv run python -m unittest discover -s tests`

---

# Plan: evaluación Ragas y observabilidad Phoenix para retrieval

## Task classification

Feature, observability, data pipeline, and documentation.

## Goal

Añadir una evaluación Ragas reproducible para los retrievers sparse, dense e hybrid
de `victus-rag`, conservando las métricas deterministas existentes y registrando
cada corrida en Phoenix mediante OTLP.

## Scope

- Grupo opcional `eval-ragas`; no se carga Ragas durante queries normales.
- Subcomando `victus-rag eval ragas` para métricas por ID.
- Artefacto JSON por corrida en `artifacts/ragas/`.
- Span OTLP `rag.eval` con los agregados de la evaluación.

## Assumptions

- El archivo de evaluación actual contiene los IDs relevantes canónicos.
- La primera etapa no usará un LLM juez ni requerirá una clave de proveedor.
- Las métricas semánticas se incorporarán después de elegir modelo, coste y corpus
  de referencias textuales.

## Steps

1. Declarar Ragas como dependencia opcional y crear el adaptador desde el contrato
   `EvaluationExample` a `SingleTurnSample`.
2. Ejecutar `IDBasedContextPrecision` e `IDBasedContextRecall` para preservar una
   señal determinista alineada con los IDs de ground truth existentes.
3. Añadir el comando CLI con selección explícita de retriever y escritura de JSON.
4. Emitir un span de evaluación sólo cuando la telemetría esté activada.
5. Documentar la decisión, operación y validar el adaptador sin requerir Ragas.

## Validation

- Tests unitarios del adaptador y del CLI.
- `uv sync --extra eval-ragas`.
- `victus-rag eval ragas --help`.
- Corrida local contra un índice/Qdrant disponibles con y sin `--telemetry`.

## Risks

- Cambios de API en Ragas: el rango se acota y las importaciones son locales al
  comando opcional.
- Métricas LLM pueden ser costosas o no deterministas: quedan explícitamente fuera
  de esta entrega inicial.

---

# Plan: indexación incremental de CanonicalEvidence en Qdrant

## Task classification

Feature, data pipeline, storage, contract change, networking, and documentation.

## Goal

Indexar de forma incremental registros de `CanonicalEvidence` desde un Parquet en
Qdrant. Cada punto representará una evidencia canónica: `evidence_text` se enviará
al endpoint BGE-M3 configurado, se validará el embedding recibido y se hará upsert
con un payload de evidencia trazable y filtrable. Al volver a ejecutar el proceso
con un Parquet ampliado, sólo se crearán los IDs que aún no existan.

## Scope

- Fuente inicial: `data/canonical_evidence.parquet`.
- Unidad indexada: `canonical_evidence`.
- Texto vectorizado: `evidence_text`.
- Motor vectorial: Qdrant, en una colección nueva y versionada.
- Embeddings: endpoint de Hugging Face que el usuario proporcionará.
- Indexación incremental por `canonical_evidence_id` estable.

## Non-goals

- No modificar ni recrear la colección actual `claims_bge_m3`.
- No generar respuestas, síntesis ni reranking.
- No reescribir `victus-processing` ni modificar el Parquet fuente.
- No guardar tokens, secretos ni cabeceras de autorización en YAML, artefactos o
  salida de consola.
- No considerar `producer_run_id` como requisito ni metadata de indexación.

## Assumptions and open dependencies

- Falta recibir la URL, formato exacto de request/response, límites de lote y método
  de autenticación del endpoint BGE-M3.
- La credencial se resolverá desde una variable de entorno acordada (por ejemplo,
  `HF_TOKEN`); nunca se imprimirá. Antes de indexar se comprobará únicamente que
  la variable exista.
- El endpoint debe devolver embeddings de dimensión uniforme. Para BGE-M3 se espera
  1024 dimensiones; la validación tomará la dimensión de la primera respuesta y la
  comprobará en todo el lote y contra la colección existente.

## Current state observations

- `data/canonical_evidence.parquet` contiene 918 filas y 918
  `canonical_evidence_id` únicos.
- `evidence_text` está presente en las 918 filas, tiene 917 valores únicos y una
  longitud máxima de 374 caracteres: no requiere chunking adicional para v1.
- Las columnas superiores incluyen `paper_id`, `evidence_type`, `organism`,
  `effect_direction`, `source_block_ids`, `observations` y `quantitative_data`.
- `source_block_ids`, `observations`, `quantitative_data` y `payload` son JSON
  serializado. `population` y `outcomes` se encuentran dentro de `payload`, no como
  columnas superiores.
- El indexador actual sólo acepta el contrato `claim_id` / `claim_text` /
  `embedding` y etiqueta todo resultado como `claim`; debe extenderse sin alterar
  el flujo de claims existente.
- La colección Qdrant local no está disponible actualmente, por lo que la validación
  de integración requerirá levantar Qdrant.

## Likely touch points

- `src/indexing/parquet_contract.py`: contrato y validación específicos de
  CanonicalEvidence, incluido el parseo seguro de JSON.
- `src/indexing/upsert.py`: creación, comprobación e inserción incremental de puntos
  de evidencia.
- `src/retrieval/query_provider.py`: cliente del endpoint remoto y autenticación por
  variable de entorno, si el contrato actual no cubre su respuesta.
- `src/retrieval/dense.py` y `src/cli.py`: comando de indexación y búsqueda de
  evidencia sin cambiar los comandos de claims existentes.
- `src/config.py` y `config/default.yaml`: configuración no secreta de colección,
  endpoint, timeout, lote y nombre de variable de token.
- `docs/` y `docs/runbooks/`: contrato de entrada, operación, reconstrucción y
  recuperación.
- `docs/adr/`: ADR breve, porque se añade una unidad de recuperación y una colección
  de producción de evidencia distinta de claims.

## Milestones

1. **Cerrar el contrato del endpoint y de salida embebida**
   - Definir URL, cuerpo de request, forma de respuesta, autenticación, límites,
     retries/timeouts y normalización requerida.
   - Definir el Parquet derivado versionado, por ejemplo
     `canonical_evidence__bge-m3__v1.parquet`, con embedding y metadata de modelo.
   - Validación: una llamada autenticada de smoke test, sin registrar el token, y
     comprobación de vector numérico no vacío y dimensión esperada.

2. **Implementar el contrato CanonicalEvidence**
   - Validar campos requeridos: `canonical_evidence_id`, `paper_id`,
     `evidence_text`, `evidence_type` y `source_block_ids`.
   - Parsear JSON estricto de `source_block_ids` y `payload`; extraer
     `population` y `outcomes` del payload cuando estén presentes.
   - Conservar `observations` y `quantitative_data` como estructuras JSON en el
     payload de Qdrant.
   - Validación: tests unitarios con registros válidos, JSON malformado, ID/texto
     vacío y campos opcionales ausentes.

3. **Generar y validar embeddings**
   - Leer el Parquet fuente en lotes, enviar sólo `evidence_text` al endpoint y
     escribir el Parquet embebido sin mutar la fuente.
   - Registrar por fila: modelo, revisión si la entrega el endpoint, dimensión,
     normalización y timestamp UTC.
   - Rechazar respuestas incompletas, no numéricas, vacías o de dimensión distinta;
     fallar con IDs afectados y sin insertar el lote defectuoso.
   - Validación: prueba con endpoint simulado y smoke test contra el endpoint real.

4. **Indexación incremental en Qdrant**
   - Crear la colección `canonical_evidence_bge_m3_v1` si no existe, con dimensión
     y distancia compatibles con BGE-M3/normalización.
   - Usar UUIDv5 determinista derivado de `canonical_evidence_id` como ID del punto.
   - Consultar los IDs existentes antes de cada lote y omitir los presentes; informar
     `inserted`, `skipped_existing`, `invalid` y `collection_count`.
   - Añadir una opción explícita y separada para reindexar/actualizar registros ya
     existentes; por defecto no habrá sobrescritura.
   - Validación: ejecutar dos veces el mismo Parquet (segunda ejecución: 0 inserts),
     después añadir un registro (exactamente 1 insert), y confirmar que un ID previo
     no cambia.

5. **Búsqueda de evidencia y contrato de resultados**
   - Añadir comandos de query para la colección de evidencia que devuelvan
     `unit_type=canonical_evidence`, texto, ID, paper, tipo, población, outcomes y
     bloques fuente.
   - Mantener `query dense` de claims compatible; no reutilizarlo si eso obliga a
     etiquetar evidencia como claim.
   - Validación: query conocida, verificación de payload, trazabilidad de
     `source_block_ids` y compatibilidad de dimensión con el embedder de query.

6. **Documentación, ADR y operación**
   - Documentar contrato de entrada/salida, variables de entorno requeridas, límites
     del endpoint, comandos de carga incremental, reconstrucción y rollback.
   - Escribir ADR para la unidad `canonical_evidence` y la colección separada.
   - Validación: `compileall`, ayuda CLI, tests unitarios, prueba de integración con
     Qdrant y prueba de reejecución incremental.

## Risks and recovery

- **Endpoint incompatible o rate-limited:** no comenzar carga masiva hasta superar
  el smoke test; usar lotes, timeout y reintentos acotados.
- **Modelo/query incompatibles:** bloquear la búsqueda si dimensión, modelo o
  normalización no concuerdan con la colección.
- **Duplicados semánticos:** conservar los 918 IDs en v1 para trazabilidad; evaluar
  deduplicación posterior sin eliminar evidencia fuente.
- **Fallo a mitad de corrida:** el Parquet embebido versionado y los IDs deterministas
  permiten reanudar; los IDs ya presentes se omiten.
- **Rollback:** usar una colección nueva por versión; eliminar únicamente esa
  colección o cambiar la configuración activa, sin tocar `claims_bge_m3`.

---

# Plan: endpoint HTTP de búsqueda para victus-agent

## Task classification

Feature, networking, storage, contract change, security, observability, and
documentation.

## Goal

Exponer `POST /v1/evidence/search` como un endpoint HTTP estable para que
`victus-agent` recupere `CanonicalEvidence` desde Qdrant. El servicio será dueño de
embedding de query, filtros de dominio permitidos, detalles de Qdrant y conversión
a `RetrievedEvidence`; el agente conservará la síntesis y la respuesta final.

## Non-goals

- No generar respuestas naturales, conclusiones ni síntesis científica.
- No cambiar el esquema o los IDs de CanonicalEvidence.
- No exponer las colecciones de claims a través de este endpoint v1.
- No añadir reranking, hybrid search ni umbrales de similitud sin una decisión y
  evaluación posterior; v1 será dense retrieval BGE-M3.
- No asumir un mecanismo de autenticación externo no especificado.

## Current state observations

- La colección `canonical_evidence_bge_m3_v1` contiene 918 puntos de dimensión
  1024 y funciona con query embeddings serverless de Hugging Face BGE-M3.
- `CanonicalEvidenceRetriever` ya ejecuta dense search y retorna texto, paper,
  tipo, población, outcomes, bloques, observaciones y datos cuantitativos, pero no
  acepta filtros Qdrant ni entrega el contrato HTTP.
- Las claves filtrables solicitadas (`organism`, `evidence_type`,
  `assertion_type`) están en el payload de Qdrant.
- La fuente CanonicalEvidence contiene intervención/exposición y comparador dentro
  del JSON `payload`. No se copiaron a los puntos existentes; por tanto hoy no se
  puede afirmar que una respuesta HTTP preserve el CanonicalEvidence completo.
- No existe servidor HTTP, framework web, Dockerfile ni contrato API actual en el
  repositorio.
- El proveedor de query por defecto es Hugging Face Inference Providers usando
  `HF_TOKEN`; Qdrant sigue siendo persistencia local Docker.

## Likely touch points

- `src/retrieval/evidence.py`: filtros Qdrant, mapeo a `RetrievedEvidence` y
  errores de backend tipados.
- `src/api/` (nuevo): aplicación FastAPI, modelos Pydantic, request ID, manejo de
  errores y endpoints de health/readiness.
- `src/cli.py`: comando no interactivo `victus-rag serve evidence`.
- `src/config.py` y `config/default.yaml`: host/port, límite de `top_k`, timeout,
  colección activa, configuración de auth y provider de query.
- `src/indexing/canonical_evidence.py`: incluir campos faltantes del payload fuente
  (`intervention_or_exposure`/`raw_exposure`, `comparator`, duration, timepoint)
  en la carga de Qdrant.
- `pyproject.toml`, `uv.lock`: framework HTTP y servidor ASGI.
- `docker-compose.yml`: servicio opcional del API sólo si se decide desplegarlo
  junto con Qdrant localmente.
- `tests/`, `docs/adr/`, `docs/runbooks/`, README: contrato, validación y operación.

## Milestones

1. **Cerrar el contrato público v1**
   - Definir modelos request/response exactos. `top_k` tendrá un rango acotado
     (propuesta: 1–50); filtros permitidos serán exclusivamente `organism`,
     `evidence_type` y `assertion_type`, cada uno como lista de strings.
   - Adaptar el ejemplo a los nombres reales: devolver `experiment_map_id` y
     `experiment_scope_id`, no inventar `experiment_id`; `population` conservará
     su tipo fuente actual (string o null), no se forzará a objeto.
   - Definir `request_id` estándar `ret_<uuid4-hex>`, `took_ms` monotónico,
     `index_version` desde la colección configurada y `retrieval_pipeline` como
     `dense_bge_m3_v1`.
   - Validación: tests Pydantic de defaults, top-k inválido y filtros inválidos.

2. **Completar el payload de evidencia y migrar el índice**
   - Extraer y conservar en Qdrant los campos originales requeridos por la respuesta
     (`intervention_or_exposure` o `raw_exposure`, `comparator`, duración y
     timepoint), sin guardar un JSON redundante completo salvo que sea necesario.
   - Crear una ruta explícita de actualización/reindex que reescriba los 918 payloads
     existentes; la política incremental actual omite IDs ya existentes y por sí sola
     no propagará esos campos nuevos.
   - Validación: inspección de puntos antes/después y test que compruebe que la
     respuesta conserva todas las claves acordadas.

3. **Implementar retrieval con filtros**
   - Construir `models.Filter` de Qdrant usando `MatchAny` y combinar cada campo
     presente con AND; múltiples valores de un mismo campo usarán OR.
   - Rechazar claves desconocidas, listas vacías, tipos no string y valores que
     excedan límites. No interpolar filtros desde texto libre.
   - Mantener la obtención serverless de embedding dentro de victus-rag y traducir
     fallos del proveedor/Qdrant a errores HTTP seguros.
   - Validación: tests de construcción de filtros y búsqueda con Qdrant en memoria;
     smoke test real con un filtro que devuelva sólo evidencia humana.

4. **Exponer el servicio ASGI**
   - Añadir FastAPI y Uvicorn como dependencias explícitas y crear una factory de
     aplicación testeable.
   - Implementar `POST /v1/evidence/search`, `GET /healthz` (proceso vivo) y
     `GET /readyz` (Qdrant y configuración de provider disponibles).
   - Entregar sólo CanonicalEvidence más `rank` y `score`; no devolver vector,
     token, configuración sensible ni payload interno no contratado.
   - Medir `took_ms`, propagar/generar request ID y loguear una línea estructurada
     por request sin texto sensible de credenciales.
   - Validación: `TestClient` para éxito, validación 422, filtros, timeout/fallo de
     provider 502/503 y forma JSON exacta.

5. **Operación server-friendly y seguridad**
   - Añadir `victus-rag serve evidence --host ... --port ...` para ejecución no
     interactiva, con valores de configuración aptos para contenedor.
   - Por defecto enlazar a loopback en desarrollo. En producción, victus-agent y
     victus-rag compartirán una red privada y el endpoint exigirá bearer token
     gestionado por `RAG_API_TOKEN` para cada request.
   - Implementar comparación de token sin filtrarlo en logs, responder 401 a token
     ausente/inválido y no abrir `0.0.0.0` fuera de la red privada configurada.
   - Añadir healthcheck y, si se solicita, un servicio `rag-api` a Docker Compose
     que reciba `HF_TOKEN` desde el entorno sin incluirlo en la imagen.
   - Validación: arranque CLI, curl local, health/readiness y reinicio de Qdrant.

6. **Documentar la integración y registrar decisión**
   - Crear ADR para el contrato HTTP y separación de responsabilidades
     `victus-rag`/`victus-agent`.
   - Crear runbook con variables de entorno, comando de servicio, códigos de error,
     rotación de `HF_TOKEN`, verificación post-deploy y rollback.
   - Documentar un ejemplo de consumo del agente con el request/response final.
   - Validación: `compileall`, tests unitarios/API, prueba de integración y revisión
     de que no aparecen secretos en logs ni configuración versionada.

## Risks and recovery

- **Campos no migrados:** publicar la API antes de completar la migración daría una
  respuesta parcialmente fiel; bloquear el despliegue hasta verificar payloads.
- **Provider serverless no disponible/rate limited:** devolver 503/502 sin fallback
  silencioso; el agente decide reintentar. Se puede activar endpoint dedicado sólo
  como configuración explícita de contingencia.
- **Exposición de red:** mantener bind local por defecto; incorporar auth o red
  privada antes de hacer el servicio remoto.
- **Cambio de colección:** versionar por colección y cambiar configuración activa;
  rollback equivale a restaurar la colección/configuración previa, sin borrar claims.

---

# Plan: trazas OTLP para el endpoint de evidencia

## Task classification

Observability, feature, and networking.

## Goal

Emitir un span `rag.query` por cada búsqueda exitosa del endpoint
`POST /v1/evidence/search`, hacia el proyecto Phoenix configurado, sin cambiar el
contrato HTTP ni registrar secretos.

## Scope

- Inicializar el proveedor OTLP una vez por aplicación.
- Reutilizar `RetrievalTelemetry` y sus atributos de recuperación existentes.
- Adaptar el payload interno de evidencia al formato que `record_payload` espera.
- Vaciar el exportador durante el apagado de la aplicación.
- Cubrir emisión y atributos del span mediante pruebas del API.

## Assumptions

- El despliegue activa `telemetry.enabled` y proporciona un endpoint OTLP alcanzable
  desde `victus-rag` (por ejemplo, `http://phoenix:4317` en una red Docker).
- La consulta y el contenido de evidencia ya se registran para los comandos CLI;
  el endpoint seguirá la misma política de telemetría.

## Steps

1. Crear la telemetría una vez desde `create_app` y conservarla en `app.state`.
2. Envolver la recuperación del endpoint con `trace_retrieval`, registrar resultado,
   colección, request ID y duración, y conservar los mapeos de respuesta existentes.
3. Registrar el apagado del proveedor para forzar el envío pendiente.
4. Añadir pruebas con telemetría espía para confirmar el ciclo de trace sin requerir
   Phoenix ni Qdrant reales.
5. Ejecutar las pruebas del API y de telemetría afectadas.

## Validation

- `uv run pytest tests/test_evidence_api.py -q`
- `uv run pytest tests -q` si el tiempo lo permite.

## Risks

- Crear providers por request provoca exportadores duplicados: se evita guardando
  una sola instancia en el estado de la aplicación.
- Un fallo de exportación no debe convertir una búsqueda válida en error HTTP.
