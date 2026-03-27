from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
from packaging.version import Version


@dataclass
class EmbedderHandle:
    name: str
    encode_dense: Any


@contextmanager
def huggingface_offline_mode(enabled: bool):
    if not enabled:
        yield
        return

    previous_hf_hub_offline = os.environ.get("HF_HUB_OFFLINE")
    previous_transformers_offline = os.environ.get("TRANSFORMERS_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        yield
    finally:
        if previous_hf_hub_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = previous_hf_hub_offline

        if previous_transformers_offline is None:
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
        else:
            os.environ["TRANSFORMERS_OFFLINE"] = previous_transformers_offline


def check_transformers_compatibility() -> str:
    try:
        import transformers
    except Exception as exc:
        raise SystemExit(
            "No se pudo importar transformers. "
            f"Error original: {exc.__class__.__name__}: {exc}."
        ) from exc

    version = transformers.__version__
    if Version(version) >= Version("5.0.0"):
        raise SystemExit(
            "La version instalada de transformers no es compatible con este flujo de "
            f"FlagEmbedding/BGE-M3: {version}. "
            "La documentacion oficial de BGE sigue mostrando uso con FlagEmbedding, "
            "pero en este entorno transformers 5.x rompe imports internos de FlagEmbedding. "
            "Usa una version 4.x compatible de transformers antes de ejecutar este flujo."
        )
    return version


def build_bge_m3_embedder(
    model_name: str, batch_size: int, local_files_only: bool
) -> EmbedderHandle:
    use_fp16 = torch.cuda.is_available()

    try:
        from FlagEmbedding import BGEM3FlagModel
    except Exception as exc:
        raise SystemExit(
            "No se pudo importar FlagEmbedding para usar BGE-M3. "
            f"Error original: {exc.__class__.__name__}: {exc}. "
            "Corrige la compatibilidad del entorno antes de ejecutar este flujo."
        ) from exc

    try:
        with huggingface_offline_mode(local_files_only):
            model = BGEM3FlagModel(
                model_name,
                use_fp16=use_fp16,
                local_files_only=local_files_only,
            )
    except Exception as exc:
        raise SystemExit(
            f"No se pudo cargar el modelo {model_name}. "
            f"Error original: {exc.__class__.__name__}: {exc}. "
            "Verifica la cache local o la conectividad a Hugging Face."
        ) from exc

    def encode_dense(texts: list[str]) -> Any:
        return model.encode(
            texts,
            batch_size=batch_size,
            max_length=8192,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )["dense_vecs"]

    return EmbedderHandle(name="FlagEmbedding", encode_dense=encode_dense)
