from __future__ import annotations

import json
from pathlib import Path

from src.eval.beir_generation.models import ClaimRecord


DEFAULT_SINGLE_PROMPT = """
# ROLE
You are an expert in Information Retrieval dataset generation.

# TASK
Generate synthetic search queries for evaluating a RAG/retrieval system.

# INPUT
You will receive a JSON list of claims.
Each claim has:
- id: stable claim identifier
- text: claim content

# INSTRUCTIONS
For each claim, generate exactly ONE natural search query that a real user or researcher could type.
The query must be answerable mainly by that claim.

# QUERY RULES
- Write queries in English.
- Prefer concise but realistic queries (roughly 6 to 18 words).
- Prefer natural search intent over keyword stuffing.
- Use light paraphrasing or synonyms.
- Do not copy the claim verbatim.
- Do not mention "claim", "document", "paper", or "according to the text".
- Do not generate broad queries that could match many unrelated claims.
- Keep the query fact-seeking, not conversational.

# ID RULES
- Copy each input id exactly.
- Do not shorten, rewrite, normalize, or hash ids.
- Preserve one output item per input claim.

# OUTPUT
Return only valid JSON.
No markdown, no explanations, no extra text.

Schema:
{
  "queries": [
    {
      "target_id": "original_claim_id",
      "generated_query": "generated search query"
    }
  ]
}

INPUT:
{claims_json}
"""

def load_prompt_template(path: Path | None, default_template: str) -> str:
    if path is None:
        return default_template
    return path.read_text(encoding="utf-8")


def render_single_prompt(template: str, claims: list[ClaimRecord]) -> str:
    payload = [{"id": claim.id, "text": claim.text} for claim in claims]
    return template.replace(
        "{claims_json}",
        json.dumps(payload, ensure_ascii=False, indent=2),
    )
