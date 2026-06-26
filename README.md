# Callme — Assistant vocal téléphonique français

Un standardiste IA qui répond aux appels à votre place : il identifie l'appelant,
filtre le démarchage et la fraude, transmet les appels légitimes, et garde une
trace de chaque conversation. Universel (tout téléphone, via renvoi d'appel VoIP),
avec mémoire des appelants côté serveur.

## Architecture (vue d'ensemble)

```
Appelant -> Numéro (renvoi) -> Twilio -(Media Streams, WebSocket)-> Serveur VoIP
                                                                        |
                      STT (Whisper) -> LLM (Mistral) -> TTS (Kokoro)    |
                                                                        |
                   Classification (démarchage/fraude/légitime)         |
                                                                        v
                                Transcription + mémoire (RAG, pgvector)
```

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

## Structure du dépôt

```
src/callme/
├── classification/   # parsing de la sortie LLM -> décision typée
├── voip/             # conversions audio + serveur de streaming temps réel
├── pipeline/         # STT / LLM / TTS (intégration)
├── rag/              # mémoire des appelants (embeddings + pgvector)
└── agent/            # orchestration agentique + outils MCP
tests/
├── unit/             # tests unitaires (logique pure)
└── integration/      # tests d'intégration (câblage)
```

## Développement

Le code suit un style imposé par **ruff** (lint + format), vérifié en CI et par
les hooks pre-commit. Les tests tournent sous **pytest** avec couverture. La CI
(GitHub Actions) exécute lint + format + tests sur Python 3.11 et 3.12, puis
construit l'image Docker.

## Feuille de route

- [x] Pipeline VoIP temps réel (Twilio Media Streams) + classification d'appels
- [x] Transcription en direct et historique côté application
- [ ] **Socle MLOps** (ce dépôt) : structure, tests, CI/CD, Docker, docs
- [ ] **RAG mémoire des appelants** (LlamaIndex + pgvector)
- [ ] **Couche agentique + MCP** (outils : mémoire, calendrier, classification)
- [ ] **Évaluation & sécurité** (harness de tests LLM, garde-fous)

## Licence

Apache-2.0.
