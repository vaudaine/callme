from abc import ABC, abstractmethod
from typing import AsyncGenerator


class BaseLLM(ABC):
    """
    Interface commune pour tous les modèles de langage.
    """

    @abstractmethod
    async def generate(self, user_text: str) -> str:
        """
        Génère une réponse complète à partir du texte utilisateur.

        Args:
            user_text: ce que l'appelant a dit

        Returns:
            Réponse complète de l'assistant
        """
        pass

    @abstractmethod
    async def generate_stream(self, user_text: str) -> AsyncGenerator[str, None]:
        """
        Génère une réponse token par token (streaming).
        Permet de commencer la synthèse TTS avant la fin de la réponse.

        Yields:
            Tokens de texte au fur et à mesure
        """
        pass

    @abstractmethod
    def reset_conversation(self) -> None:
        """Réinitialise l'historique de conversation."""
        pass

    @abstractmethod
    def load(self) -> None:
        """Charge le modèle en mémoire."""
        pass

    @abstractmethod
    def unload(self) -> None:
        """Libère le modèle de la mémoire."""
        pass
