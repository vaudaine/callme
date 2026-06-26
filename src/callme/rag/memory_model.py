"""Transformation d'un appel terminé en « souvenirs » indexables.

Un appel = une liste de tours (appelant / assistant). On le découpe en passages
courts et autonomes (un échange = une question + sa réponse), chacun devenant un
souvenir avec ses métadonnées (qui, quand, type d'appel).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime


@dataclass(frozen=True)
class MemoryRecord:
    """Un passage mémorisable, prêt à être encodé puis stocké."""

    caller_id: str
    text: str
    call_type: str = "inconnu"
    interlocuteur: str = "inconnu"
    objet: str = "inconnu"
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def metadata(self) -> dict:
        """Métadonnées stockées à côté du vecteur (filtrage + affichage)."""
        return {
            "caller_id": self.caller_id,
            "call_type": self.call_type,
            "interlocuteur": self.interlocuteur,
            "objet": self.objet,
            "timestamp": self.timestamp,
        }


def _speaker_label(speaker: str) -> str:
    return "Assistant" if speaker == "assistant" else "Appelant"


def chunk_conversation(
    conversation: list[dict],
    caller_id: str,
    call_type: str = "inconnu",
    interlocuteur: str = "inconnu",
    objet: str = "inconnu",
    timestamp: str | None = None,
) -> list[MemoryRecord]:
    """Découpe une conversation en souvenirs (un par échange appelant→assistant).

    Un « échange » regroupe une prise de parole de l'appelant et la réponse de
    l'assistant qui suit, pour garder un passage autonome et porteur de sens.
    Les tours sans contenu sont ignorés.

    Args:
        conversation: liste de ``{"speaker": "caller"|"assistant", "text": ...}``.
        caller_id: identifiant de l'appelant (voir :mod:`identity`).
        call_type / interlocuteur: classification de l'appel.
        timestamp: ISO 8601 ; par défaut l'instant courant (UTC).

    Returns:
        La liste des :class:`MemoryRecord`. Vide si rien d'exploitable.
    """
    ts = timestamp or datetime.now(UTC).isoformat()

    # Nettoie : on ne garde que les tours avec du texte
    turns = [
        (t.get("speaker", "caller"), t.get("text", "").strip())
        for t in conversation
        if t.get("text", "").strip()
    ]

    records: list[MemoryRecord] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            records.append(
                MemoryRecord(
                    caller_id=caller_id,
                    text="\n".join(buffer),
                    call_type=call_type,
                    interlocuteur=interlocuteur,
                    objet=objet,
                    timestamp=ts,
                )
            )
            buffer.clear()

    for speaker, text in turns:
        line = f"{_speaker_label(speaker)} : {text}"
        # On clôt l'échange après chaque réponse de l'assistant
        if speaker == "assistant":
            buffer.append(line)
            flush()
        else:
            # Nouvelle prise de parole appelant : si un échange était en cours
            # sans réponse assistant, on le clôt avant de commencer le suivant.
            if buffer and buffer[-1].startswith("Appelant"):
                flush()
            buffer.append(line)
    flush()

    return records
