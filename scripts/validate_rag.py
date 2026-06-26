"""Validation manuelle de la mémoire des appelants (brique RAG).

Cycle complet, sans serveur ni appel réel :
  1. construit la mémoire (embeddings locaux + pgvector),
  2. indexe une conversation fictive de "Paul",
  3. récupère le contexte pour un nouvel appel de Paul,
  4. vérifie que le filtre par appelant fonctionne (un autre appelant ne voit
     pas les souvenirs de Paul).

Prérequis :
  - docker compose up -d        (pgvector en route)
  - pip install -e ".[rag]"
  - cp .env.example .env        (DATABASE_URL renseignée)

Lancer :
  python scripts/validate_rag.py
"""

from __future__ import annotations

import os

from callme.rag import caller_id, chunk_conversation
from callme.rag.service import CallerMemory


def _load_env() -> None:
    """Charge .env minimalement (sans dépendance python-dotenv)."""
    if os.path.exists(".env"):
        for line in open(".env", encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())


def main() -> None:
    _load_env()

    print("1) Construction de la mémoire (chargement du modèle d'embedding)...")
    memory = CallerMemory.from_env()
    print("   OK\n")

    # --- Appel n°1 de Paul : on l'indexe ---
    paul_id = caller_id("06 12 34 56 78", "Paul")
    print(f"2) Indexation d'un appel de Paul (caller_id={paul_id})")
    conversation = [
        {"speaker": "caller", "text": "Bonjour, je suis Paul."},
        {"speaker": "assistant", "text": "Bonjour Paul, que puis-je pour vous ?"},
        {
            "speaker": "caller",
            "text": "Je voulais parler à Marie du repas de dimanche.",
        },
        {
            "speaker": "assistant",
            "text": "Très bien, je transmets votre message à Marie.",
        },
    ]
    records = chunk_conversation(
        conversation, caller_id=paul_id, call_type="legitime", interlocuteur="Paul"
    )
    n = memory.index_records(records)
    print(f"   {n} souvenir(s) indexé(s)\n")

    # --- Appel n°2 de Paul : on récupère son contexte ---
    print("3) Nouvel appel de Paul -> récupération de son contexte")
    context = memory.context_for_prompt(paul_id, query="repas de dimanche")
    print("   Contexte récupéré :")
    print("   " + (context.replace("\n", "\n   ") if context else "(vide)"))
    print()

    # --- Vérif isolation : un autre appelant ne voit pas Paul ---
    print("4) Vérification de l'isolation par appelant")
    other_id = caller_id("07 99 88 77 66", "Inconnu")
    other_context = memory.retrieve(other_id, query="repas de dimanche")
    print(
        f"   Souvenirs visibles par un autre appelant : {len(other_context)} "
        "(doit être 0)\n"
    )

    ok = bool(context) and len(other_context) == 0
    print("RÉSULTAT :", "✅ la mémoire fonctionne" if ok else "❌ quelque chose cloche")


if __name__ == "__main__":
    main()
