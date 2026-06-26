"""Pipeline STT (Whisper) / LLM (Mistral) / TTS (Kokoro).

L'implémentation concrète vit dans ``factory.py`` (copié depuis ton ancien
``pipeline.py``). Elle est importée paresseusement pour que le reste du package
``callme`` s'importe même sans les dépendances lourdes (torch, llama.cpp…).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pour les linters/type-checkers uniquement
    from callme.pipeline.factory import create_pipeline_from_config


def create_pipeline_from_config(config_path: str):
    """Crée le pipeline depuis un fichier YAML (délègue à factory.py)."""
    from callme.pipeline.factory import (
        create_pipeline_from_config as _impl,
    )

    return _impl(config_path)


__all__ = ["create_pipeline_from_config"]
