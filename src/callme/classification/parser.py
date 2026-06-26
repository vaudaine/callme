"""Parsing de la réponse du LLM de classification d'appels.

Le LLM répond en deux parties séparées par une ligne ``###`` :

    <phrase parlée à l'appelant>
    ###
    TYPE: demarchage|frauduleux|legitime|inconnu
    INTERLOCUTEUR: ...
    OBJET: ...
    ACTION: continuer|raccrocher

Ce module isole le parsing dans une fonction pure (sans effet de bord), ce qui
le rend trivial à tester unitairement et réutilisable côté serveur VoIP.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Types d'appel reconnus par le système de classification.
VALID_TYPES: frozenset[str] = frozenset(
    {"demarchage", "frauduleux", "legitime", "inconnu"}
)

#: Actions possibles décidées par le LLM.
VALID_ACTIONS: frozenset[str] = frozenset({"continuer", "raccrocher"})

_UNKNOWN = "inconnu"


@dataclass(frozen=True)
class ParsedResponse:
    """Résultat structuré du parsing d'une réponse du LLM."""

    spoken: str
    type: str
    interlocuteur: str
    objet: str
    action: str

    @property
    def should_hang_up(self) -> bool:
        """Vrai si le LLM demande de raccrocher."""
        return self.action == "raccrocher"


def parse_llm_response(raw: str) -> ParsedResponse:
    """Sépare la phrase parlée des métadonnées autour de ``###``.

    Robuste par construction : tolère l'absence de ``###`` (tout devient parlé),
    les valeurs contenant un ``:`` (ex. ``14:30``) et les lignes parasites.
    """
    spoken = ""
    call_type = _UNKNOWN
    interlocuteur = _UNKNOWN
    objet = _UNKNOWN
    action = "continuer"

    if "###" in raw:
        spoken_part, meta_part = raw.split("###", 1)
        spoken = spoken_part.strip()
        for line in meta_part.splitlines():
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, _, value = line.partition(":")
            key = key.strip().upper()
            value = value.strip()
            if key == "TYPE":
                call_type = value.lower()
            elif key == "INTERLOCUTEUR":
                interlocuteur = value
            elif key == "OBJET":
                objet = value
            elif key == "ACTION":
                action = value.lower()
    else:
        spoken = raw.strip()

    return ParsedResponse(
        spoken=spoken,
        type=call_type,
        interlocuteur=interlocuteur,
        objet=objet,
        action=action,
    )
