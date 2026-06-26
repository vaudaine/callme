# 3. pgvector (Postgres) pour la mémoire des appelants

Date : 2026-06-07

## Statut
Accepté

## Contexte
La mémoire des appelants exige du stockage relationnel (historique) ET de la
recherche vectorielle (similarité). Options : pgvector, Pinecone, Qdrant,
Weaviate, Chroma.

## Décision
Utiliser **Postgres + pgvector** (via Supabase, offre gratuite, région UE).
Une seule base pour le relationnel et les vecteurs, sous le volume visé
(< 10M vecteurs), avec conformité RGPD par l'hébergement UE.

## Conséquences
- Pas de service supplémentaire à opérer ni à synchroniser.
- Requêtes hybrides (SQL + vecteur) simples.
- Qdrant Cloud reste l'option si l'échelle/débit l'exige un jour.
