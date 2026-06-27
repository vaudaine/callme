"""Garde-fous sur les sorties du LLM.

Principe d'ingénierie : on ne fait jamais confiance à un petit modèle pour
respecter un format ou rester dans les clous. On **encadre** ses sorties côté
serveur. Ces fonctions sont pures (sans I/O) et testées, et sont réutilisées
par le serveur VoIP.
"""

from __future__ import annotations

import re

# Étiquettes de métadonnées qui ne doivent JAMAIS être prononcées
# (le modèle oublie parfois le délimiteur '###' et les crache en clair).
_META_LABEL_RE = re.compile(r"#|(?:TYPE|INTERLOCUTEUR|OBJET|ACTION|MESSAGE)\s*:")

# Numéros : on masque les chiffres pour les logs (RGPD).
_DIGITS_RE = re.compile(r"\d{3,}")


def strip_metadata(text: str) -> str:
    """Retire tout ce qui suit (et inclut) la première étiquette de métadonnées.

    Garantit qu'on ne prononce jamais ``TYPE:/INTERLOCUTEUR:/...`` même si le
    modèle a oublié le délimiteur ``###``.
    """
    match = _META_LABEL_RE.search(text)
    return text[: match.start()] if match else text


def is_degenerate(spoken: str) -> bool:
    """Vrai si la partie parlée est inexploitable (vide après nettoyage).

    Utilisé pour décider de ne rien prononcer plutôt que de dire n'importe quoi.
    """
    return not strip_metadata(spoken).strip()


def enforce_max_sentences(text: str, max_sentences: int = 3) -> str:
    """Tronque à ``max_sentences`` phrases (réponses téléphoniques = courtes).

    Garde-fou contre les réponses à rallonge d'un modèle bavard.
    """
    if max_sentences <= 0:
        return text
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    kept = [p for p in parts if p][:max_sentences]
    return " ".join(kept)


def mask_phone(value: str) -> str:
    """Masque les chiffres d'un numéro pour les logs (garde 2 premiers/derniers)."""

    def repl(m: re.Match) -> str:
        digits = m.group(0)
        if len(digits) <= 4:
            return digits
        return digits[:2] + "•" * (len(digits) - 4) + digits[-2:]

    return _DIGITS_RE.sub(repl, value)
