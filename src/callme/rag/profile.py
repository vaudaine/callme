"""Profil évolutif d'un appelant : un résumé court, mis à jour à chaque appel.

Différence avec les souvenirs RAG : ceux-ci sont *append-only* et vectorisés
(on en accumule un par échange) ; le profil, lui, est UNE fiche mutable par
appelant. Il donne au LLM un contexte concis et fiable dès le début de l'appel,
sans dépendre de la recherche vectorielle. Les deux sont complémentaires :
  - profil  -> « qui est cette personne, en deux phrases » (au début) ;
  - RAG     -> « le détail pertinent pour CE qu'elle demande » (à chaque tour).

Ce module ne contient que la construction du prompt (logique pure, testable).
Le stockage SQL vit dans :mod:`callme.rag.profile_store`.
"""

from __future__ import annotations


def _format_conversation(conversation: list[dict]) -> str:
    lines = []
    for turn in conversation:
        text = turn.get("text", "").strip()
        if not text:
            continue
        who = "Assistant" if turn.get("speaker") == "assistant" else "Appelant"
        lines.append(f"{who} : {text}")
    return "\n".join(lines)


def build_summary_prompt(
    previous_summary: str | None,
    conversation: list[dict],
    interlocuteur: str = "inconnu",
) -> str:
    """Construit l'instruction de mise à jour de la fiche appelant.

    On donne au modèle la fiche actuelle + le nouvel appel, et on lui demande
    une fiche mise à jour, courte et factuelle.
    """
    prev = (previous_summary or "").strip() or "(aucune fiche pour l'instant)"
    convo = _format_conversation(conversation) or "(appel sans contenu)"
    return (
        "Tu tiens une fiche mémo TRÈS COURTE sur un appelant récurrent, pour "
        "t'en souvenir lors de ses prochains appels.\n"
        f"Nom connu : {interlocuteur}\n"
        f"Fiche actuelle : {prev}\n\n"
        f"Nouvel appel :\n{convo}\n\n"
        "Rédige la fiche MISE À JOUR en 1 à 3 phrases, factuelle, à la troisième "
        "personne : qui est la personne, ce qu'elle veut, les faits utiles à "
        "retenir (rendez-vous, engagements, préférences). N'invente rien. "
        "Réponds UNIQUEMENT avec la fiche, sans préambule."
    )
