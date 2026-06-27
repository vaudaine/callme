# Callme — Assistant vocal téléphonique français

Un standardiste IA qui répond aux appels à votre place : il identifie l'appelant,
filtre le démarchage et la fraude, transmet les appels légitimes, et **se souvient**
des appelants d'un appel à l'autre. Universel (tout téléphone, via renvoi d'appel
VoIP), avec mémoire des appelants côté serveur.

## Architecture (vue d'ensemble)

```
Appelant -> Numéro (renvoi) -> Twilio -(Media Streams, WebSocket)-> Serveur VoIP
                                                                        |
                      STT (Whisper) -> LLM (Mistral) -> TTS (Kokoro)    |
                                                                        |
        Classification (démarchage / fraude / légitime) + garde-fous    |
                                                                        v
              Mémoire des appelants :  profil évolutif (SQL)
                                     + souvenirs RAG (embeddings + pgvector)
```

À chaque appel : le serveur reconnaît l'appelant par son numéro, injecte sa
**fiche** (résumé fiable) et les **souvenirs pertinents** récupérés par RAG, puis
met à jour la fiche en fin d'appel. Les sorties du LLM passent par des
**garde-fous** (jamais prononcer les métadonnées, raccrochage robuste, masquage
RGPD des numéros).

Détails dans [`docs/architecture.md`](docs/architecture.md). Les décisions
techniques sont tracées dans [`docs/adr/`](docs/adr/).

## Démarrage rapide

Prérequis : Python >= 3.11.

```bash
make install        # projet + outils de dev
make hooks          # active les hooks pre-commit

make lint           # ruff (lint + format check)
make test           # pytest
make cov            # tests + couverture

make run            # serveur VoIP (uvicorn, port 8080)
```

## Pipeline IA (runtime lourd)

Le pipeline STT/LLM/TTS (`src/callme/pipeline/`) nécessite une stack CUDA
(torch, llama-cpp-python compilé, faster-whisper, kokoro). Elle s'installe à
part de la partie légère :

```bash
# Stack CUDA complète (torch, llama.cpp, F5-TTS...) — Linux/WSL + GPU NVIDIA
bash scripts/install.sh

# Partie pip-propre du pipeline (sans CUDA)
pip install -e ".[pipeline]"
```

Place le modèle Mistral dans `models/` et lance `make run`. Le client de test
`scripts/watch_transcript.py` affiche la transcription en direct sans l'app.

## Mémoire des appelants (RAG)

La mémoire combine deux sources complémentaires :

- **Profil évolutif** (`caller_profiles`, table SQL) : une fiche courte par
  appelant, mise à jour par le LLM à chaque appel. Contexte fiable et concis.
- **Souvenirs RAG** (pgvector) : les échanges passés, vectorisés (embeddings
  locaux multilingues via sentence-transformers), récupérés par similarité à
  chaque tour selon ce que dit l'appelant, avec un re-ranking optionnel.

```bash
pip install -e ".[rag]"     # LlamaIndex + sentence-transformers + pgvector
docker compose up -d        # Postgres + pgvector en local
cp .env.example .env        # DATABASE_URL, EMBEDDING_MODEL, RERANK
```

La mémoire est **optionnelle** (activée si `DATABASE_URL` est présente) avec repli
gracieux : un souci de base ne fait jamais planter un appel. Le re-ranking est
activé par défaut, désactivable avec `RERANK=0`.

## Évaluation et garde-fous

Le système est **mesuré** et ses sorties sont **encadrées**.

```bash
# Classification sur le vrai LLM (exactitude, F1, matrice de confusion, erreurs)
python -m callme.eval.run_eval

# Récupération RAG, A/B sans vs avec re-ranking (recall@k, precision@k, MRR)
python -m callme.eval.run_retrieval_eval
```

- `callme.eval` : métriques pures (classification + récupération) et un harnais
  qui applique un prédicteur injecté à un jeu de cas versionné (`eval/datasets/`).
- `callme.guardrails` : protections pures et testées des sorties LLM
  (ne jamais prononcer les métadonnées, détection de réponse dégénérée, masquage
  RGPD), réutilisées par le serveur.

## Structure du dépôt

```
src/callme/
├── classification/   # parsing robuste de la sortie LLM -> décision typée
├── voip/             # conversions audio + serveur de streaming temps réel
├── pipeline/         # STT / LLM / TTS (intégration)
├── rag/              # mémoire des appelants : profil (SQL) + souvenirs (pgvector)
├── eval/             # métriques, harnais, jeux de données, runners
├── guardrails.py     # garde-fous sur les sorties du LLM
└── agent/            # orchestration agentique + outils MCP (à venir)
tests/
├── unit/             # tests unitaires (logique pure)
└── integration/      # tests d'intégration (câblage)
```

## Développement

Le code suit un style imposé par **ruff** (lint + format), vérifié en CI et par
les hooks pre-commit. Les tests tournent sous **pytest** avec couverture. La CI
(GitHub Actions) exécute lint + format + tests sur Python 3.11 et 3.12, puis
construit l'image Docker. Le code de service ML migré (pipeline) et les runners
live (qui nécessitent GPU ou base) sont exclus du lint/couverture à dessein.

## Feuille de route

- [x] Pipeline VoIP temps réel (Twilio Media Streams) + classification d'appels
- [x] Transcription en direct et historique côté application
- [x] **Socle MLOps** : structure, tests, CI/CD, Docker, docs
- [x] **RAG mémoire des appelants** (LlamaIndex + pgvector + profil évolutif)
- [x] **Évaluation & garde-fous** (harnais de tests LLM, métriques, guardrails)
- [ ] **Couche agentique + MCP** (outils : mémoire, calendrier, raccrochage)

## Licence

Apache-2.0.
