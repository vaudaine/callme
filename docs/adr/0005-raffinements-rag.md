# 5. Raffinements RAG : re-ranking + profil d'appelant

Date : 2026-06-27

## Statut
Accepté

## Contexte
Le RAG de base (embedding + plus proche voisin) fonctionne, mais deux limites :
1. les 3 plus proches voisins bruts ne sont pas toujours les plus pertinents ;
2. les souvenirs s'accumulent (append-only) et deviennent redondants/bruités.

## Décision
**Re-ranking (#1)** : on récupère large (20 candidats) par embedding, puis un
cross-encoder multilingue les re-classe finement et on garde le top-3. Optionnel
(activé par `RERANK=1`), chargement paresseux, repli gracieux.

**Profil d'appelant (#2)** : en plus des souvenirs vectorisés, on maintient UNE
fiche courte par appelant (table SQL `caller_profiles`), mise à jour par le LLM
à chaque appel. Injectée au début (contexte fiable et concis) ; le RAG fournit
le détail pertinent à chaque tour. Les deux sources sont composées avant injection.

## Conséquences
- Meilleure pertinence (re-ranking) et robustesse long terme (profil dédié).
- Le profil est déterministe et concis ; il ne dépend pas de la recherche.
- Coût : un modèle cross-encoder en plus (optionnel), une table SQL en plus,
  une complétion LLM supplémentaire en fin d'appel (hors temps de conversation).
- Séparation claire : pur (rerank, build_summary_prompt) vs I/O (profile_store).
