from abc import ABC, abstractmethod
from typing import AsyncGenerator
import numpy as np


class BaseTTS(ABC):
    """
    Interface commune pour tous les moteurs TTS.
    """

    @abstractmethod
    async def synthesize(self, text: str) -> np.ndarray:
        """
        Synthétise un texte complet en audio.

        Args:
            text: texte à synthétiser

        Returns:
            Tableau numpy float32 contenant l'audio PCM
        """
        pass

    @abstractmethod
    async def synthesize_stream(
        self, text_chunks: AsyncGenerator[str, None]
    ) -> AsyncGenerator[np.ndarray, None]:
        """
        Synthétise du texte au fur et à mesure qu'il arrive (streaming).
        Commence à synthétiser dès qu'une phrase est complète.

        Args:
            text_chunks: générateur asynchrone de fragments de texte

        Yields:
            Chunks audio numpy
        """
        pass

    @abstractmethod
    def load(self) -> None:
        """Charge le modèle en mémoire."""
        pass

    @abstractmethod
    def unload(self) -> None:
        """Libère le modèle de la mémoire."""
        pass

    def _split_sentences(self, text: str) -> list[str]:
        """
        Découpe un texte en phrases pour le streaming.
        Synthétise phrase par phrase plutôt qu'attendre le texte complet.
        """
        import re
        sentences = re.split(r'(?<=[.!?,;])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
