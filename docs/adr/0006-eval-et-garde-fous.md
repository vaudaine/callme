# 6. Évaluation et garde-fous

Date : 2026-06-27

## Statut
Accepté

## Contexte
Un système à base de LLM doit être **mesuré** (sinon on pilote à l'aveugle) et
**encadré** (un petit modèle dérape : format, hallucinations, raccrochage raté).

## Décision
**Garde-fous** (`callme.guardrails`, purs et testés) centralisent les protections
de sortie : `strip_metadata` (ne jamais prononcer les métadonnées même sans
délimiteur), `is_degenerate`, `enforce_max_sentences`, `mask_phone` (RGPD). Le
serveur VoIP les réutilise au lieu de logique inline.

**Évaluation** (`callme.eval`) sépare le pur du live :
- `metrics.py` : classification (exactitude, P/R/F1, confusion) et récupération
  (recall@k, precision@k, MRR) — purs, testés ;
- `harness.py` : applique un prédicteur/récupérateur (injecté) à un jeu de cas —
  testable avec des faux, branchable sur le vrai système ;
- `datasets/` : jeux de cas versionnés ;
- `run_eval.py` : runner CLI sur le vrai pipeline.

## Conséquences
- Des chiffres objectifs (exactitude de classification, qualité de récupération).
- Les protections sont testées une fois, réutilisées partout.
- Inversion de dépendance : le harnais ne dépend pas du LLM, donc testable.
- Robustesse du parseur renforcée (raccrochage tolérant, métadonnées sans `###`).
