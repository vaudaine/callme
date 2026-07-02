"""Réputation des numéros appelants : compteurs de classification par numéro.

Donnée **globale et partagée** (pas privée à un destinataire) : si un numéro
arnaque quelqu'un, tout le monde a intérêt à le savoir. La clé est donc le seul
numéro normalisé — pas d'owner_id ici (contrairement aux souvenirs/profils).

On distingue les classements **automatiques** (par l'IA) et **manuels** (par
l'humain via l'app), car un classement humain fait autorité et sera pondéré
différemment dans l'app.

Ce module est pur (calculs sur des dicts) et testable sans base ; la persistance
SQL est dans :class:`PhoneReputationStore`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

CLASSES = ("frauduleux", "demarchage", "legitime", "inconnu")


def _empty_counts() -> dict[str, int]:
    return dict.fromkeys(CLASSES, 0)


@dataclass
class Reputation:
    """Réputation d'un numéro : compteurs IA et humain par classe."""

    phone: str
    auto: dict[str, int] = field(default_factory=_empty_counts)
    manual: dict[str, int] = field(default_factory=_empty_counts)

    def bump(self, call_type: str, manual: bool = False) -> None:
        """Incrémente le compteur de la classe (auto par défaut, ou manuel)."""
        if call_type not in CLASSES:
            call_type = "inconnu"
        target = self.manual if manual else self.auto
        target[call_type] += 1

    def total_auto(self) -> int:
        return sum(self.auto.values())

    def total_manual(self) -> int:
        return sum(self.manual.values())

    def percentages(self, *, prefer_manual: bool = True) -> dict[str, float]:
        """Pourcentage par classe pour l'affichage (pop-up de l'app).

        Si ``prefer_manual`` et qu'il existe au moins un classement humain, on se
        base sur les compteurs manuels (l'humain fait autorité) ; sinon sur l'IA.
        Renvoie un dict vide si aucune donnée.
        """
        use_manual = prefer_manual and self.total_manual() > 0
        counts = self.manual if use_manual else self.auto
        total = sum(counts.values())
        if total == 0:
            return {}
        return {cls: 100.0 * counts[cls] / total for cls in CLASSES}

    def dominant(self, *, prefer_manual: bool = True) -> str | None:
        """Classe majoritaire (pour un verdict rapide), ou None si aucune donnée."""
        pct = self.percentages(prefer_manual=prefer_manual)
        if not pct:
            return None
        return max(pct, key=pct.get)

    def prefilter_verdict(
        self,
        *,
        min_calls: int = 3,
        threshold: float = 75.0,
        structural_verdict: str | None = None,
    ) -> str | None:
        """Verdict de pré-filtrage en début d'appel, ou None si on ne tranche pas.

        On ne pré-filtre que si l'on a assez d'historique (``min_calls``) et qu'une
        classe indésirable (frauduleux/démarchage) domine au-delà de ``threshold``
        pour-cent. Un classement **humain** suffit à trancher même avec peu d'appels.

        ``structural_verdict`` : signal externe basé sur un fait structurel du
        numéro (ex. préfixe ARCEP réservé au démarchage, cf. :mod:`callme.rag.arcep`),
        utilisé UNIQUEMENT si l'historique comportemental est insuffisant
        (``total_auto() < min_calls``) et qu'aucun classement humain n'existe — un
        historique réel, ou le choix d'un humain, prime sur une présomption
        structurelle.
        Renvoie ``"frauduleux"`` / ``"demarchage"`` à bloquer, sinon ``None``.
        """
        # Un signalement humain explicite fait foi immédiatement.
        for cls in ("frauduleux", "demarchage"):
            if self.manual[cls] > 0 and self.manual[cls] >= max(self.manual.values()):
                return cls

        if self.total_auto() >= min_calls:
            pct = self.percentages(prefer_manual=False)
            for cls in ("frauduleux", "demarchage"):
                if pct.get(cls, 0.0) >= threshold:
                    return cls
            return None

        # Pas assez d'historique comportemental. Un classement humain déjà posé
        # (même "legitime"/"inconnu") prime aussi sur la présomption structurelle.
        if self.total_manual() > 0:
            return None

        if structural_verdict in ("frauduleux", "demarchage"):
            return structural_verdict
        return None

    def should_block(
        self,
        *,
        auto_filter: bool,
        min_calls: int = 3,
        threshold: float = 75.0,
        structural_verdict: str | None = None,
    ) -> bool:
        """Faut-il raccrocher d'emblée sur ce numéro ?

        Seulement si l'utilisateur a activé le filtrage auto (``auto_filter``) ET
        que le verdict de pré-filtrage est indésirable. Sinon on ne bloque pas
        (on se contente d'avertir ailleurs).
        """
        if not auto_filter:
            return False
        return (
            self.prefilter_verdict(
                min_calls=min_calls,
                threshold=threshold,
                structural_verdict=structural_verdict,
            )
            is not None
        )
