# PLANS.md

## Goal

Implementar `dense retrieval v1` usando `BAAI/bge-m3` sobre Qdrant y exponer en la CLI las opciones necesarias para indexar, consultar y correr benchmarks comparables con el baseline sparse.

## Scope

* Completar el retrieval denso end-to-end sobre la colección de claims en Qdrant.
* Reutilizar `BGE-M3` tanto para indexación como para query encoding.
* Agregar comandos CLI para `query dense`, `eval dense` y `eval dense-beir`.
* Mantener el formato de resultados y de IDs alineado con sparse para poder comparar métricas.
* Actualizar runbook si cambia el flujo operativo visible.

## Assumptions

* La colección dense seguirá usando una sola representación vectorial por claim en esta etapa.
* `Qdrant` seguirá siendo el backend de serving y benchmark para dense.
* El dataset de evaluación actual sirve como baseline inicial también para dense.
* No se implementa hybrid ni reranking en esta tarea.

## Steps

1. Inspeccionar la arquitectura actual de indexing, retrieval, eval y CLI.
   Status: completed
2. Normalizar el payload dense en Qdrant para incluir IDs y metadatos comparables con sparse.
   Status: pending
3. Implementar búsqueda dense y formateo de resultados sobre Qdrant + BGE-M3.
   Status: pending
4. Extender evaluación offline y BEIR para dense.
   Status: pending
5. Extender CLI e interfaz interactiva con opciones dense orientadas a benchmark.
   Status: pending
6. Validar sintaxis, ayudas CLI y flujos locales que no requieran red/modelo descargado.
   Status: pending

## Validation

* `./.venv/bin/python cli.py --help`
* `./.venv/bin/python cli.py query dense --help`
* `./.venv/bin/python cli.py eval dense --help`
* `./.venv/bin/python cli.py eval dense-beir --help`
* `./.venv/bin/python -m compileall src`

Validación operativa adicional, si el entorno tiene Qdrant activo y el modelo disponible:

* `./.venv/bin/python cli.py index dense --limit 5 --recreate --local-files-only`
* `./.venv/bin/python cli.py query dense --query "mediterranean diet lower risk metabolic syndrome" --top-k 5 --local-files-only`
* `./.venv/bin/python cli.py eval dense --top-k 5 --local-files-only`

## Risks

* Si `BAAI/bge-m3` no está cacheado localmente, los flujos dense no podrán ejecutarse sin descarga.
* Si Qdrant no está levantado, dense query/eval fallarán aunque la CLI esté correctamente implementada.
* Cambiar el payload dense puede requerir reindexar para tener resultados y benchmarks consistentes.
