"""Préfixes réglementaires ARCEP réservés au démarchage téléphonique.

Depuis 2023, l'ARCEP impose aux centres d'appels d'utiliser des « Numéros
Polyvalents Vérifiés » (NPV) pour toute prospection commerciale sortante ; les
numéros mobiles (06/07) et les numéros géographiques ordinaires sont interdits
pour cet usage. Un appel entrant depuis l'un de ces préfixes est donc, par
construction réglementaire, du démarchage — même dès le tout premier appel
reçu de ce numéro, sans attendre d'historique.

Source (à revérifier périodiquement, la liste peut évoluer) :
https://www.arcep.fr/ (plan de numérotation, tranches NPV réservées au démarchage)

Ce module est pur (une constante + une fonction) : c'est un fait structurel sur
la forme du numéro, pas un comportement observé — contrairement à
:mod:`callme.rag.reputation`, qui accumule des classements au fil des appels.
"""

from __future__ import annotations

from callme.rag.identity import normalize_phone

# Préfixes NPV, exprimés en forme normalisée (+33<préfixe national sans le 0>).
# Métropole : 0162, 0163, 0270, 0271, 0377, 0378, 0424, 0425, 0568, 0569, 0948, 0949
# Outre-mer : 09475 à 09479
ARCEP_DEMARCHAGE_PREFIXES: tuple[str, ...] = (
    "+33162",
    "+33163",
    "+33270",
    "+33271",
    "+33377",
    "+33378",
    "+33424",
    "+33425",
    "+33568",
    "+33569",
    "+33948",
    "+33949",
    "+339475",
    "+339476",
    "+339477",
    "+339478",
    "+339479",
)


def is_arcep_demarchage_prefix(phone: str | None) -> bool:
    """True si le numéro appartient à une plage NPV réservée au démarchage.

    Normalise d'abord le numéro (accepte ``01 62 ...``, ``+33162...``,
    ``0033162...``) avant de comparer le préfixe.
    """
    normalized = normalize_phone(phone)
    if not normalized:
        return False
    return normalized.startswith(ARCEP_DEMARCHAGE_PREFIXES)
