"""Évaluation de la récupération RAG sur la VRAIE base, avec A/B du re-ranking.

Démarche :
  1. on seede une base de souvenirs étiquetés (chaque passage commence par un
     tag ``[VIN]``, ``[HEURE]``… qui sert d'identifiant) pour un appelant de test ;
  2. pour chaque requête du jeu de données, on récupère le top-k SANS puis AVEC
     re-ranking, et on compare recall@k / precision@k / MRR.

C'est une petite expérience A/B : « le cross-encoder améliore-t-il vraiment la
récupération sur MES données ? ». Répondre par des chiffres, pas par l'intuition.

Prérequis : docker compose up -d (pgvector), pip install -e ".[rag]".
Usage :
    python -m callme.eval.run_retrieval_eval
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from callme.eval.harness import evaluate_retrieval
from callme.rag.memory_model import MemoryRecord
from callme.rag.service import DEFAULT_RERANK_MODEL, CallerMemory

DATASET = Path(__file__).parent / "datasets" / "retrieval_cases.json"
EVAL_CALLER = "tel:+33000000000"  # appelant fictif dédié à l'évaluation
TAG_RE = re.compile(r"\[([A-Z]+)\]")

# Souvenirs étiquetés à indexer (le tag en tête sert d'identifiant).
SEED_PASSAGES = [
    "[VIN] Paul a dit qu'il apporterait du vin rouge pour le repas.",
    "[HEURE] Le rendez-vous est fixé à midi pile.",
    "[MARIE] Paul souhaitait parler à Marie au sujet de l'organisation.",
    "[JOUR] Le repas aura lieu dimanche prochain.",
    "[DESSERT] Sophie se charge d'apporter la tarte aux pommes en dessert.",
    "[METEO] Paul a demandé s'il fallait prévoir un parapluie.",
    "[ADRESSE] La maison se trouve au bout du chemin de la Lucienne.",
]


def _load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())


def _seed(memory: CallerMemory) -> None:
    records = [
        MemoryRecord(caller_id=EVAL_CALLER, text=text, interlocuteur="Paul")
        for text in SEED_PASSAGES
    ]
    n = memory.index_records(records)
    print(f"Base d'évaluation seedée : {n} souvenir(s) étiquetés.")


def _make_retriever(memory: CallerMemory, k: int):
    """Renvoie une fonction requête -> liste de tags (ordre de récupération)."""

    def retrieve(query: str) -> list[str]:
        passages = memory.retrieve(EVAL_CALLER, query, top_k=k)
        tags = []
        for p in passages:
            m = TAG_RE.search(p)
            if m:
                tags.append(m.group(1))
        return tags

    return retrieve


def _run_arm(name: str, memory: CallerMemory, cases: list[dict], k: int) -> dict:
    retriever = _make_retriever(memory, k)
    res = evaluate_retrieval(retriever, cases, k=k)
    print(
        f"  {name:18s} | recall@{k}={res['recall_at_k']:.0%} "
        f"precision@{k}={res['precision_at_k']:.0%} MRR={res['mrr']:.2f}"
    )
    return res


def main() -> None:
    _load_dotenv()
    database_url = os.environ["DATABASE_URL"]
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    k = 3

    print("Chargement des embeddings + connexion pgvector…")
    # Bras A : sans re-ranking
    plain = CallerMemory.create(database_url, rerank_model=None)
    _seed(plain)  # seede une seule fois (même table partagée)

    # Bras B : avec re-ranking (même base, on ajoute juste le reclassement)
    reranked = CallerMemory.create(database_url, rerank_model=DEFAULT_RERANK_MODEL)

    print("\n=== A/B récupération (sans vs avec re-ranking) ===")
    _run_arm("sans re-ranking", plain, cases, k)
    _run_arm("avec re-ranking", reranked, cases, k)
    print(
        "\nNote : si les deux lignes sont identiques, le re-ranking n'apporte "
        "rien à cette échelle — c'est une conclusion valable, pas un échec."
    )


if __name__ == "__main__":
    main()
