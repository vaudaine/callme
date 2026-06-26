"""Parsing de la réponse du LLM en partie parlée + métadonnées de classification."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

DELIMITER = "###"


class CallType(StrEnum):
    """Classification de l'appel produite par l'assistant."""

    DEMARCHAGE = "demarchage"
    FRAUDULEUX = "frauduleux"
    LEGITIME = "legitime"
    INCONNU = "inconnu"

    @classmethod
    def coerce(cls, value: str) -> CallType:
        """Convertit une chaîne en CallType, avec repli sur INCONNU."""
        try:
            return cls(value.strip().lower())
        except ValueError:
            return cls.INCONNU


class Action(StrEnum):
    """Action à effectuer à l'issue du tour de parole."""

    CONTINUER = "continuer"
    RACCROCHER = "raccrocher"

    @classmethod
    def coerce(cls, value: str) -> Action:
        """Convertit une chaîne en Action, avec repli sur CONTINUER."""
        try:
            return cls(value.strip().lower())
        except ValueError:
            return cls.CONTINUER


@dataclass(frozen=True)
class LLMResponse:
    """Réponse structurée de l'assistant pour un tour de parole."""

    spoken: str
    call_type: CallType
    interlocuteur: str
    objet: str
    action: Action

    @property
    def should_hangup(self) -> bool:
        """Vrai si l'assistant a décidé de raccrocher."""
        return self.action is Action.RACCROCHER


def parse_llm_response(raw: str) -> LLMResponse:
    """Découpe la réponse brute du LLM autour de ``###`` (robuste aux formats imparfaits)."""
    spoken = ""
    call_type = CallType.INCONNU
    interlocuteur = "inconnu"
    objet = "inconnu"
    action = Action.CONTINUER

    if DELIMITER in raw:
        spoken_part, meta_part = raw.split(DELIMITER, 1)
        spoken = spoken_part.strip()
        for line in meta_part.splitlines():
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, _, value = line.partition(":")
            key = key.strip().upper()
            value = value.strip()
            if key == "TYPE":
                call_type = CallType.coerce(value)
            elif key == "INTERLOCUTEUR":
                interlocuteur = value or "inconnu"
            elif key == "OBJET":
                objet = value or "inconnu"
            elif key == "ACTION":
                action = Action.coerce(value)
    else:
        spoken = raw.strip()

    return LLMResponse(
        spoken=spoken,
        call_type=call_type,
        interlocuteur=interlocuteur,
        objet=objet,
        action=action,
    )
