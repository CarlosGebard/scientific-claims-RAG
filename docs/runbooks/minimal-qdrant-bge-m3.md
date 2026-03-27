# Runbook: BGE-M3 -> Qdrant

## Objetivo

Ejemplo minimo para:

1. leer `claim_text` desde `claims/*.claims.json`
2. generar embeddings densos con BGE-M3
3. guardar los vectores en Qdrant

## Prerrequisitos

* Qdrant accesible en `http://localhost:6333`
* Entorno Python en `./.venv`
* Dependencias ya instaladas: `FlagEmbedding`, `qdrant-client`, `torch`

## Paso 1: levantar Qdrant

```bash
docker compose up -d qdrant
```

Verificacion:

```bash
docker compose ps
```

## Paso 2: indexar una muestra pequena

Esto permite validar el flujo sin procesar todos los claims:

```bash
./.venv/bin/python cli.py index dense --limit 5 --recreate
```

Resultado esperado:

* se crea la coleccion `claims_bge_m3`
* se insertan 5 puntos
* la salida imprime `collection`, `inserted_points`, `collection_count` y `vector_size`

## Paso 3: indexar todos los claims

```bash
./.venv/bin/python cli.py index dense --recreate
```

Si el modelo ya esta cacheado y quieres evitar trafico de red:

```bash
./.venv/bin/python cli.py index dense --limit 5 --recreate --local-files-only
```

## Notas operativas

* La CLI usa solo `claim_text` como texto de embedding
* El resto del claim se guarda en Qdrant dentro de `payload.metadata`
* Si no hay GPU, el flujo usa CPU automaticamente
* La CLI valida primero la version de `transformers` y falla de inmediato si detecta `5.x`
* La CLI usa `FlagEmbedding` de forma obligatoria y falla de inmediato con un error explicito si el entorno no puede importar o cargar BGE-M3
* La primera carga del modelo `BAAI/bge-m3` puede tardar y requerir descarga si no esta en cache

## CLI disponible

```bash
./.venv/bin/python cli.py index dense --help
```

## Paso 4: consultar dense retrieval

```bash
./.venv/bin/python cli.py query dense \
  --query "mediterranean diet lower risk metabolic syndrome" \
  --top-k 5
```

Si necesitas salida estructurada:

```bash
./.venv/bin/python cli.py query dense \
  --query "mediterranean diet lower risk metabolic syndrome" \
  --top-k 5 \
  --json
```

## Paso 5: correr benchmark offline local

```bash
./.venv/bin/python cli.py eval dense --top-k 5
```

## Paso 6: correr benchmark BEIR

Primero exporta el dataset BEIR local si todavia no existe:

```bash
./.venv/bin/python cli.py eval export-beir --output-dir data/beir/claims_sparse_v1
```

Luego corre la evaluacion dense:

```bash
./.venv/bin/python cli.py eval dense-beir \
  --beir-dir data/beir/claims_sparse_v1 \
  --k-values 1 3 5 10
```

## Notas adicionales

* Si la coleccion dense fue creada con una version anterior de la CLI, conviene reindexar con `--recreate` para que el payload en Qdrant incluya `external_id`, `paper_id` y `source_locator`.
* En este entorno la carga de `BAAI/bge-m3` sigue dependiendo de tener cache local valida o conectividad real a Hugging Face.
