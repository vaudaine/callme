"""Runner d'évaluation sur le VRAI système (CLI).

Charge le pipeline IA, fait classer chaque transcription par le LLM, parse la
réponse, et calcule les métriques (exactitude, F1 par classe, matrice de
confusion). C'est le pont entre le harnais (pur) et le système réel.

Usage :
    python -m callme.eval.run_eval                 # jeu de données par défaut
    python -m callme.eval.run_eval mon_jeu.json
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from callme.classification import parse_llm_response
from callme.eval.harness import evaluate_classification
from callme.pipeline import create_pipeline_from_config

LABELS = ["demarchage", "frauduleux", "legitime"]
DEFAULT_DATASET = Path(__file__).parent / "datasets" / "classification_cases.json"


def _make_classifier(pipeline):
    """Renvoie une fonction transcription -> (type d'appel, action), via le LLM."""

    def classify(transcript: str) -> tuple[str, str]:
        pipeline.llm.reset_conversation()
        raw = asyncio.run(pipeline.llm.generate(transcript))
        parsed = parse_llm_response(raw)
        return parsed.call_type.value, parsed.action.value

    return classify


def _print_report(res: dict) -> None:
    print("\n=== Évaluation classification ===")
    print(f"Cas évalués       : {res['n']}")
    print(f"Exactitude type   : {res['accuracy']:.1%}")
    print(f"Exactitude action : {res['action_accuracy']:.1%}\n")
    print("Par classe (précision / rappel / F1) :")
    for label in [*LABELS, "macro"]:
        m = res["per_class"][label]
        print(
            f"  {label:12s} : {m['precision']:.0%} / {m['recall']:.0%} / {m['f1']:.0%}"
        )
    print("\nMatrice de confusion (lignes = vrai, colonnes = prédit) :")
    header = "            " + " ".join(f"{x[:8]:>9s}" for x in LABELS)
    print(header)
    for true_label in LABELS:
        row = res["confusion"][true_label]
        cells = " ".join(f"{row[p]:>9d}" for p in LABELS)
        print(f"  {true_label:9s} {cells}")

    # Les erreurs sont le plus instructif : on les liste.
    errors = [p for p in res["predictions"] if p["gold"] != p["pred"]]
    if errors:
        print(f"\nErreurs ({len(errors)}) :")
        for e in errors:
            extrait = e["transcript"][:70]
            print(f"  [{e['gold']} → {e['pred']}] {extrait}…")


def main() -> None:
    dataset = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATASET
    cases = json.loads(dataset.read_text(encoding="utf-8"))

    print("Chargement du pipeline IA (peut prendre un moment)…")
    config_path = os.environ.get("CALLME_CONFIG", "config.yaml")
    pipeline = create_pipeline_from_config(config_path)
    pipeline.load_all()

    classify = _make_classifier(pipeline)
    res = evaluate_classification(classify, cases, LABELS)
    _print_report(res)


if __name__ == "__main__":
    main()
