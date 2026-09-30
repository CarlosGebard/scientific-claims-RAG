from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")
NORMALIZED_TEXT_PATTERN = re.compile(r"[^a-z0-9]+")


@dataclass
class ClaimDocument:
    external_id: str
    paper_id: str
    claim_index: int
    source_path: str
    source_locator: str
    claim_text: str
    retrieval_text: str
    support_section: str | None
    evidence_span: str | None
    metadata: dict[str, Any]


@dataclass
class ContextUnit:
    context_id: str
    paper_id: str
    source_path: str
    source_locator: str
    title: str
    level: int | None
    text: str
    metadata: dict[str, Any]


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text)]


def normalize_label(value: str | None) -> str:
    if not value:
        return ""
    return NORMALIZED_TEXT_PATTERN.sub(" ", value.lower()).strip()


def canonical_paper_id_from_path(json_path: Path) -> str:
    name = json_path.name
    suffixes = (".claims.json", ".final.json", ".filtered.json", ".json")
    stem = name
    for suffix in suffixes:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    if "__doi-" in stem:
        return stem.split("__", 1)[1]
    return stem


def preferred_path_key(path: Path) -> tuple[int, int, str]:
    canonical_name = path.name.startswith("doi-") or path.parent.name.startswith("doi-")
    return (0 if canonical_name else 1, len(path.name), path.as_posix())


def select_preferred_paths(paths: list[Path]) -> list[Path]:
    grouped: dict[str, list[Path]] = defaultdict(list)
    for path in paths:
        grouped[canonical_paper_id_from_path(path)].append(path)

    selected: list[Path] = []
    for candidates in grouped.values():
        selected.append(sorted(candidates, key=preferred_path_key)[0])
    return sorted(selected)


def build_claim_metadata(item: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in item.items()
        if key not in {"claim_text", "support_section", "evidence_span"}
    }


def load_claim_documents(data_dir: Path) -> list[ClaimDocument]:
    claims_dir = data_dir / "claims"
    claim_paths = select_preferred_paths(sorted(claims_dir.glob("*.claims.json")))
    if not claim_paths:
        return load_claim_documents_from_parquet(data_dir / "claims_embedded.parquet")

    documents: list[ClaimDocument] = []

    for json_path in claim_paths:
        paper_id = canonical_paper_id_from_path(json_path)
        items = json.loads(json_path.read_text(encoding="utf-8"))
        for claim_index, item in enumerate(items):
            claim_text = item.get("claim_text")
            if not claim_text:
                continue

            external_id = f"claim::{paper_id}::{claim_index}"
            documents.append(
                ClaimDocument(
                    external_id=external_id,
                    paper_id=paper_id,
                    claim_index=claim_index,
                    source_path=str(json_path),
                    source_locator=f"{json_path.name}#{claim_index}",
                    claim_text=claim_text,
                    retrieval_text=claim_text,
                    support_section=item.get("support_section"),
                    evidence_span=item.get("evidence_span"),
                    metadata=build_claim_metadata(item),
                )
            )

    if not documents:
        raise SystemExit(f"No se encontraron claims con claim_text en {claims_dir}")
    return documents


def load_claim_documents_from_parquet(parquet_path: Path) -> list[ClaimDocument]:
    if not parquet_path.exists():
        raise SystemExit(
            "No se encontraron claims JSON ni Parquet para construir el indice sparse. "
            f"Ruta esperada: {parquet_path}"
        )
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise SystemExit("pyarrow es requerido para leer claims desde Parquet.") from exc

    table = pq.read_table(parquet_path, columns=["claim_id", "claim_text"])
    documents: list[ClaimDocument] = []
    for claim_index, row in enumerate(table.to_pylist()):
        claim_id = row.get("claim_id")
        claim_text = row.get("claim_text")
        if not claim_id or not claim_text:
            continue
        documents.append(
            ClaimDocument(
                external_id=str(claim_id),
                paper_id="parquet",
                claim_index=claim_index,
                source_path=str(parquet_path),
                source_locator=f"{parquet_path.name}#{claim_index}",
                claim_text=str(claim_text),
                retrieval_text=str(claim_text),
                support_section=None,
                evidence_span=None,
                metadata={},
            )
        )

    if not documents:
        raise SystemExit(f"No se encontraron claims validas en {parquet_path}")
    return documents


def load_context_units(data_dir: Path) -> list[ContextUnit]:
    context_paths = select_preferred_paths(sorted(data_dir.glob("filtered/**/*.final.json")))
    contexts: list[ContextUnit] = []

    for json_path in context_paths:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        paper = payload.get("paper", {})
        paper_id = paper.get("paper_id") or canonical_paper_id_from_path(json_path)

        for section_index, section in enumerate(payload.get("sections", [])):
            section_title = (section.get("title") or f"Section {section_index}").strip()
            section_text = (section.get("text") or "").strip()
            if not section_title and not section_text:
                continue

            contexts.append(
                ContextUnit(
                    context_id=f"context::{paper_id}::{section_index}",
                    paper_id=paper_id,
                    source_path=str(json_path),
                    source_locator=f"{json_path.name}#{section_index}",
                    title=section_title,
                    level=section.get("level"),
                    text=section_text,
                    metadata={
                        "paper_title": paper.get("title"),
                        "paper_year": paper.get("year"),
                        "doi": paper.get("doi"),
                        "authors": paper.get("authors"),
                        "subsection_count": len(section.get("subsections", [])),
                    },
                )
            )

    return contexts


def build_context_links(contexts: list[ContextUnit]) -> dict[tuple[str, str], list[str]]:
    links: dict[tuple[str, str], list[str]] = defaultdict(list)
    for context in contexts:
        normalized_title = normalize_label(context.title)
        if normalized_title:
            links[(context.paper_id, normalized_title)].append(context.context_id)
    return links


def bm25_idf(num_documents: int, doc_frequency: int) -> float:
    return math.log(1.0 + ((num_documents - doc_frequency + 0.5) / (doc_frequency + 0.5)))


def build_index_document(
    claims: list[ClaimDocument],
    contexts: list[ContextUnit],
) -> dict[str, Any]:
    document_frequency: Counter[str] = Counter()
    postings: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    serialized_claims: list[dict[str, Any]] = []
    total_length = 0
    context_links = build_context_links(contexts)

    for claim in claims:
        tokens = tokenize(claim.retrieval_text)
        term_freqs = Counter(tokens)
        doc_length = sum(term_freqs.values())
        total_length += doc_length

        for term in term_freqs:
            document_frequency[term] += 1
        for term, tf in term_freqs.items():
            postings[term].append({"external_id": claim.external_id, "tf": tf})

        claim_payload = asdict(claim)
        claim_payload["context_ids"] = context_links.get(
            (claim.paper_id, normalize_label(claim.support_section)),
            [],
        )
        claim_payload["doc_length"] = doc_length
        claim_payload["term_freqs"] = dict(term_freqs)
        serialized_claims.append(claim_payload)

    num_documents = len(serialized_claims)
    average_document_length = total_length / num_documents if num_documents else 0.0

    return {
        "schema_name": "ClaimSparseRetrievalIndex",
        "version": "0.2.0",
        "config": {
            "token_pattern": TOKEN_PATTERN.pattern,
            "bm25": {"k1": 1.5, "b": 0.75},
            "retrieval_unit": "claim",
            "retrieval_text_field": "claim_text",
            "context_expansion": "support_section_title_match",
        },
        "stats": {
            "num_documents": num_documents,
            "average_document_length": average_document_length,
            "unit_counts": {"claim": num_documents},
            "context_unit_count": len(contexts),
            "vocabulary_size": len(document_frequency),
        },
        "document_frequency": dict(document_frequency),
        "postings": dict(postings),
        "claims": serialized_claims,
        "contexts": [asdict(context) for context in contexts],
    }


def save_index(index_document: dict[str, Any], index_path: Path) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index_document, indent=2), encoding="utf-8")


def load_index(index_path: Path) -> dict[str, Any]:
    if not index_path.exists():
        raise SystemExit(
            f"No existe el indice sparse en {index_path}. Ejecuta primero index sparse."
        )
    return json.loads(index_path.read_text(encoding="utf-8"))


def get_serialized_claims(index_document: dict[str, Any]) -> list[dict[str, Any]]:
    claims = index_document.get("claims")
    if claims is not None:
        return claims

    legacy_units = index_document.get("units", [])
    return [unit for unit in legacy_units if unit.get("unit_type") == "claim"]


def get_context_map(index_document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    contexts = index_document.get("contexts", [])
    return {context["context_id"]: context for context in contexts}


def compute_result_snippet(text: str, max_chars: int = 220) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return f"{compact[: max_chars - 3]}..."


def expand_claim_context(
    claim_payload: dict[str, Any],
    contexts_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    context_matches = [
        contexts_by_id[context_id]
        for context_id in claim_payload.get("context_ids", [])
        if context_id in contexts_by_id
    ]
    return {
        "support_section": claim_payload.get("support_section"),
        "evidence_span": claim_payload.get("evidence_span"),
        "context_matches": context_matches,
    }


def search_index(index_document: dict[str, Any], query: str, top_k: int) -> dict[str, Any]:
    query_terms = tokenize(query)
    if not query_terms:
        raise SystemExit("La consulta no contiene tokens utilizables.")

    claims = get_serialized_claims(index_document)
    claims_by_id = {claim["external_id"]: claim for claim in claims}
    contexts_by_id = get_context_map(index_document)
    scores: defaultdict[str, float] = defaultdict(float)
    explanations: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)

    stats = index_document["stats"]
    config = index_document["config"]["bm25"]
    num_documents = stats["num_documents"]
    avgdl = stats["average_document_length"] or 1.0
    k1 = config["k1"]
    b = config["b"]

    for term in sorted(set(query_terms)):
        doc_frequency = index_document["document_frequency"].get(term)
        if not doc_frequency:
            continue

        idf = bm25_idf(num_documents=num_documents, doc_frequency=doc_frequency)
        for posting in index_document["postings"][term]:
            external_id = posting["external_id"]
            claim = claims_by_id.get(external_id)
            if claim is None:
                continue
            tf = posting["tf"]
            doc_length = claim["doc_length"]
            denominator = tf + k1 * (1 - b + b * (doc_length / avgdl))
            contribution = idf * ((tf * (k1 + 1)) / denominator)
            scores[external_id] += contribution
            explanations[external_id].append(
                {
                    "term": term,
                    "term_frequency": tf,
                    "document_frequency": doc_frequency,
                    "idf": round(idf, 6),
                    "contribution": round(contribution, 6),
                }
            )

    ranked_ids = sorted(scores, key=lambda external_id: scores[external_id], reverse=True)
    results: list[dict[str, Any]] = []

    for rank, external_id in enumerate(ranked_ids[:top_k], start=1):
        claim = claims_by_id[external_id]
        term_matches = sorted(
            explanations[external_id],
            key=lambda item: item["contribution"],
            reverse=True,
        )
        results.append(
            {
                "rank": rank,
                "score": round(scores[external_id], 6),
                "external_id": external_id,
                "unit_type": "claim",
                "paper_id": claim["paper_id"],
                "source_path": claim["source_path"],
                "source_locator": claim["source_locator"],
                "snippet": compute_result_snippet(claim["claim_text"]),
                "claim_text": claim["claim_text"],
                "metadata": claim["metadata"],
                "grounding": expand_claim_context(claim, contexts_by_id),
                "matched_terms": term_matches,
            }
        )

    return {
        "query": query,
        "query_terms": query_terms,
        "top_k": top_k,
        "result_count": len(results),
        "results": results,
    }


def build_sparse_index(data_dir: Path, index_path: Path) -> dict[str, Any]:
    claims = load_claim_documents(data_dir)
    contexts = load_context_units(data_dir)
    index_document = build_index_document(claims, contexts)
    save_index(index_document, index_path)
    return {
        "index_path": str(index_path),
        "num_documents": index_document["stats"]["num_documents"],
        "unit_counts": index_document["stats"]["unit_counts"],
        "context_unit_count": index_document["stats"]["context_unit_count"],
        "vocabulary_size": index_document["stats"]["vocabulary_size"],
        "average_document_length": round(index_document["stats"]["average_document_length"], 4),
    }


def print_search_results(search_payload: dict[str, Any]) -> None:
    print(f"Query: {search_payload['query']}")
    print(f"Tokens: {', '.join(search_payload['query_terms'])}")
    print("")

    if not search_payload["results"]:
        print("No hubo coincidencias para la consulta.")
        return

    for result in search_payload["results"]:
        print(f"[{result['rank']}] {result['external_id']} (score={result['score']})")
        print(f"  source: {result['source_locator']}")
        if result["grounding"]["support_section"]:
            print(f"  support_section: {result['grounding']['support_section']}")
        print(f"  claim_text: {result['snippet']}")
        if result["grounding"]["evidence_span"]:
            print(
                "  evidence_span: "
                f"{compute_result_snippet(result['grounding']['evidence_span'], max_chars=180)}"
            )
        if result["grounding"]["context_matches"]:
            titles = ", ".join(
                context["title"] for context in result["grounding"]["context_matches"]
            )
            print(f"  context_matches: {titles}")
        print("  matched_terms:")
        for item in result["matched_terms"]:
            print(
                "    "
                f"{item['term']} -> tf={item['term_frequency']}, "
                f"idf={item['idf']}, contribution={item['contribution']}"
            )
        print("")
