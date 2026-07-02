"""Parsing de la réponse du LLM en partie parlée + métadonnées de classification."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

DELIMITER = "###"

# Repli : si le modèle oublie le délimiteur '###' mais crache quand même des
# étiquettes de métadonnées, on coupe au début de la première étiquette.
_META_LABEL_RE = re.compile(
    r"^\s*(?:TYPE|INTERLOCUTEUR|OBJET|ACTION|MESSAGE|RENDEZVOUS)\s*:",
    re.IGNORECASE | re.MULTILINE,
)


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
        """Convertit une chaîne en Action, avec repli sur CONTINUER.

        Tolérant : le petit modèle écrit parfois « raccroché », « transmis et
        raccroché »… On détecte la racine « raccroch » plutôt qu'un mot exact.
        """
        v = value.strip().lower()
        try:
            return cls(v)
        except ValueError:
            if "raccroch" in v:
                return cls.RACCROCHER
            return cls.CONTINUER


@dataclass(frozen=True)
class LLMResponse:
    """Réponse structurée de l'assistant pour un tour de parole."""

    spoken: str
    call_type: CallType
    interlocuteur: str
    objet: str
    action: Action
    # Outil émis par le modèle : message à transmettre à l'utilisateur (ou None).
    message: str | None = None
    # Outil émis par le modèle : rendez-vous demandé par l'appelant (ou None).
    rendezvous: str | None = None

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
    message: str | None = None
    rendezvous: str | None = None

    meta_part = None
    if DELIMITER in raw:
        spoken_part, meta_part = raw.split(DELIMITER, 1)
        spoken = spoken_part.strip()
    else:
        # Pas de délimiteur : si des étiquettes de métadonnées apparaissent
        # quand même, on coupe là (le modèle a oublié le '###').
        match = _META_LABEL_RE.search(raw)
        if match:
            spoken = raw[: match.start()].strip()
            meta_part = raw[match.start() :]
        else:
            spoken = raw.strip()

    if meta_part is not None:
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
            elif key == "MESSAGE":
                # Outil émis par le modèle : le contenu à transmettre.
                message = value or None
            elif key == "RENDEZVOUS":
                # Outil émis par le modèle : le créneau/objet demandé.
                rendezvous = value or None

    return LLMResponse(
        spoken=spoken,
        call_type=call_type,
        interlocuteur=interlocuteur,
        objet=objet,
        action=action,
        message=message,
        rendezvous=rendezvous,
    )
