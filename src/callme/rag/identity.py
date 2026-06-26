"""Identité d'un appelant : produit un identifiant stable pour retrouver son
historique. Le numéro de téléphone est prioritaire ; à défaut, on se rabat sur
le nom déclaré (normalisé).

L'identifiant sert de filtre dans la base vectorielle : on ne récupère que les
souvenirs du *même* appelant.
"""

from __future__ import annotations

import re
import unicodedata

# Préfixe utilisé quand on identifie par nom (pas de numéro fiable disponible).
_NAME_PREFIX = "name:"
_PHONE_PREFIX = "tel:"


def normalize_phone(raw: str | None) -> str | None:
    """Normalise un numéro français en forme canonique ``+33XXXXXXXXX``.

    Gère les formes ``0X...``, ``+33X...``, ``0033X...`` et les séparateurs
    (espaces, points, tirets). Renvoie ``None`` si l'entrée ne ressemble pas à
    un numéro exploitable.
    """
    if not raw:
        return None

    # Ne garde que les chiffres et un éventuel '+' initial
    cleaned = re.sub(r"[^\d+]", "", raw.strip())
    if not cleaned:
        return None

    # 0033... -> +33...
    if cleaned.startswith("0033"):
        cleaned = "+33" + cleaned[4:]
    # 00<pays>... -> +<pays>...
    elif cleaned.startswith("00"):
        cleaned = "+" + cleaned[2:]
    # 0X XX XX XX XX (national français) -> +33X...
    elif cleaned.startswith("0") and len(cleaned) == 10:
        cleaned = "+33" + cleaned[1:]

    # À ce stade on attend +<indicatif><numéro> ; au moins 8 chiffres utiles
    digits = re.sub(r"\D", "", cleaned)
    if len(digits) < 8:
        return None

    if not cleaned.startswith("+"):
        # Numéro sans indicatif et non reconnu : on le préfixe en français
        cleaned = "+33" + digits

    return cleaned


def normalize_name(raw: str | None) -> str | None:
    """Normalise un nom déclaré : minuscules, sans accents ni espaces multiples.

    Renvoie ``None`` pour les valeurs vides ou le marqueur ``inconnu``.
    """
    if not raw:
        return None
    name = raw.strip().lower()
    if not name or name == "inconnu":
        return None
    # Retire les accents (é -> e) pour un appariement robuste
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c))
    # Espaces multiples -> simple espace
    name = re.sub(r"\s+", " ", name).strip()
    return name or None


def caller_id(phone: str | None, name: str | None) -> str | None:
    """Identifiant stable de l'appelant : numéro prioritaire, nom en secours.

    Renvoie ``None`` si ni numéro ni nom exploitables (appelant non
    identifiable -> pas de mémoire à récupérer ni à enregistrer).
    """
    norm_phone = normalize_phone(phone)
    if norm_phone:
        return _PHONE_PREFIX + norm_phone
    norm_name = normalize_name(name)
    if norm_name:
        return _NAME_PREFIX + norm_name
    return None
