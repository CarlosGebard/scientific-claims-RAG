from __future__ import annotations

import json
from typing import Any

from src.eval.beir_generation.models import GeneratedSingleQuery


SINGLE_QUERY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "queries": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "target_id": {"type": "string"},
                    "generated_query": {"type": "string"},
                },
                "required": ["target_id", "generated_query"],
            },
        },
    },
    "required": ["queries"],
}

class OpenAIQueryGenerator:
    def __init__(self, model: str, temperature: float = 0.2) -> None:
        try:
            from openai import OpenAI
        except Exception as exc:
            raise SystemExit("La dependencia `openai` es requerida. Ejecuta `uv sync`.") from exc

        self.client = OpenAI()
        self.model = model
        self.temperature = temperature

    def generate_single_batch(self, prompt: str) -> list[GeneratedSingleQuery]:
        payload = self._generate_json(
            prompt=prompt,
            schema_name="single_specificity_query_batch",
            schema=SINGLE_QUERY_SCHEMA,
        )
        queries = payload["queries"]
        if not isinstance(queries, list) or not queries:
            raise SystemExit("Respuesta LLM invalida: `queries` debe ser una lista no vacia.")
        return [
            GeneratedSingleQuery(
                target_id=str(item["target_id"]),
                generated_query=str(item["generated_query"]),
            )
            for item in queries
        ]

    def _generate_json(self, prompt: str, schema_name: str, schema: dict[str, Any]) -> dict[str, Any]:
        try:
            request_payload: dict[str, Any] = {
                "model": self.model,
                "input": [
                    {
                        "role": "system",
                        "content": "Return only valid JSON that matches the required schema.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": schema_name,
                        "strict": True,
                        "schema": schema,
                    }
                },
            }
            if not self.model.startswith("gpt-5"):
                request_payload["temperature"] = self.temperature

            response = self.client.responses.create(
                **request_payload,
            )
        except Exception as exc:
            raise SystemExit(
                "OpenAI no pudo generar la query sintetica. "
                f"model={self.model}. Error original: {exc.__class__.__name__}: {exc}"
            ) from exc

        raw_text = getattr(response, "output_text", "")
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Respuesta LLM no es JSON valido: {raw_text}") from exc
        if not isinstance(payload, dict):
            raise SystemExit(f"Respuesta LLM no es un objeto JSON: {raw_text}")
        return payload
