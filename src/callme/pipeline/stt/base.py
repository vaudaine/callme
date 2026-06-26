from abc import ABC, abstractmethod
from typing import AsyncGenerator
import numpy as np


class BaseSTT(ABC):
    """
    Interface commune pour tous les moteurs STT.
    Tout nouveau moteur doit hériter de cette classe
    et implémenter les deux méthodes ci-dessous.
    """

    @abstractmethod
    async def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        """
        Transcrit un tableau audio complet en texte.

        Args:
            audio      : tableau numpy float32, valeurs entre -1.0 et 1.0
            sample_rate: fréquence d'échantillonnage (ex: 16000)

        Returns:
            Texte transcrit
        """
        pass

    @abstractmethod
    async def transcribe_stream(
        self, audio_chunks: AsyncGenerator[np.ndarray, None], sample_rate: int
    ) -> AsyncGenerator[str, None]:
        """
        Transcrit un flux audio en temps réel, chunk par chunk.
        Yielde des fragments de texte au fur et à mesure.

        Args:
            audio_chunks: générateur asynchrone de tableaux numpy
            sample_rate : fréquence d'échantillonnage

        Yields:
            Fragments de texte transcrits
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
