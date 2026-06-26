# 4. Mémoire des appelants par RAG (LlamaIndex + pgvector)

Date : 2026-06-26

## Statut
Accepté

## Contexte
Pour se différencier des filtres on-device (Samsung/Google), l'assistant doit
**se souvenir** des appelants d'un appel à l'autre. Besoin : retrouver les
échanges passés avec un appelant pour répondre de façon informée.

## Décision
RAG avec **LlamaIndex** (orchestration), **sentence-transformers** multilingue
en local (embeddings, privé, gratuit) et **pgvector** (stockage). Identification
de l'appelant par numéro (prioritaire) puis nom déclaré (secours). Filtrage
strict par appelant à la récupération (jamais de mélange entre appelants).

Stockage **local** (Postgres/pgvector) plutôt que cloud : cohérent avec les
embeddings locaux et la sensibilité des transcriptions (RGPD). Le code bascule
local ↔ Supabase via la seule variable `DATABASE_URL`.

## Conséquences
- Données sensibles conservées en local par défaut ; bascule cloud triviale.
- Une stack RAG de plus à installer (extra `[rag]`), isolée des autres.
- Latence dominée par l'embedding (~90 ms), pas par pgvector (~5-8 ms).
