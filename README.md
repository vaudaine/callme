# Callme — Assistant vocal téléphonique français

Un standardiste téléphonique IA qui répond aux appels à votre place : il **identifie**
l'appelant, **filtre** le démarchage et la fraude, **transmet** les appels et messages
légitimes, et **se souvient** des appelants d'un appel à l'autre. Universel (tout
téléphone, via renvoi d'appel VoIP), entièrement en français, avec mémoire et
réputation côté serveur.

> Pile temps réel **STT → LLM → TTS** sur VoIP · **RAG** mémoire des appelants ·
> couche **agentique** à outils exposés en **MCP** · **évaluation** chiffrée et
> **garde-fous** · 95 tests, CI/CD, Docker.

## Sommaire

- [Aperçu](#aperçu)
- [Architecture](#architecture)
- [Démarrage rapide](#démarrage-rapide)
- [Mémoire des appelants (RAG)](#mémoire-des-appelants-rag)
- [Réputation et filtrage](#réputation-et-filtrage)
- [Couche agentique et MCP](#couche-agentique-et-mcp)
- [Évaluation et garde-fous](#évaluation-et-garde-fous)
- [Structure du dépôt](#structure-du-dépôt)
- [Feuille de route](#feuille-de-route)

## Aperçu

À la réception d'un appel, Callme reconnaît l'appelant par son numéro, charge sa
**fiche** (profil persistant) et ses **souvenirs** (récupérés par RAG), puis mène la
conversation : il classe l'appel (démarchage / fraude / légitime), prend un message
si besoin, transmet, et raccroche proprement. Chaque numéro alimente une **réputation**
partagée qui permet, à terme, de pré-filtrer les indésirables.

Les capacités métier (classer, raccrocher, chercher un souvenir, prendre un message)
sont exposées comme **outils**, pilotables soit par le modèle local en temps réel,
soit par un client **MCP** externe (testé avec Claude Desktop).

## Architecture

```
Appelant ─▶ Numéro (renvoi) ─▶ Twilio ═(Media Streams, WebSocket)═▶ Serveur VoIP
                                                                        │
              STT (Whisper) ─▶ LLM (Mistral) ─▶ TTS (Kokoro)            │
                                                                        │
   Classification + garde-fous ──▶ Couche agentique (outils) ──▶ Décision
                                                                        │
            Mémoire appelant : profil (SQL) + souvenirs (pgvector)      │
            Réputation du numéro (compteurs par classe, SQL)            ▼
                              Outils aussi exposés via MCP (stdio / SSE)
```

Décisions techniques tracées dans [`docs/adr/`](docs/adr/) (8 ADR) ; vue détaillée
dans [`docs/architecture.md`](docs/architecture.md).

## Démarrage rapide

Prérequis : Python ≥ 3.11.

```bash
make install        # projet + outils de dev
make hooks          # hooks pre-commit
make lint           # ruff (lint + format)
make test           # pytest
make cov            # tests + couverture
make run            # serveur VoIP (uvicorn, port 8080)
```

### Pipeline IA (runtime lourd)

Le pipeline STT/LLM/TTS nécessite une stack CUDA (torch, llama-cpp-python, faster-whisper,
kokoro), installée à part :

```bash
bash scripts/install.sh        # stack CUDA (Linux/WSL + GPU NVIDIA)
pip install -e ".[pipeline]"   # partie pip-propre
```

Place le modèle Mistral dans `models/` puis `make run`. Le client de test
`scripts/watch_transcript.py` affiche la transcription en direct sans l'app.

## Mémoire des appelants (RAG)

Deux sources complémentaires, par appelant :

- **Profil évolutif** (`caller_profiles`, SQL) : une fiche courte et fiable,
  mise à jour par le LLM à chaque appel.
- **Souvenirs** (pgvector) : les échanges passés, vectorisés (embeddings locaux
  multilingues), récupérés par similarité à chaque tour selon ce que dit l'appelant.

```bash
pip install -e ".[rag]"     # LlamaIndex + sentence-transformers + pgvector
cp .env.example .env        # POSTGRES_PASSWORD, DATABASE_URL, EMBEDDING_MODEL…
docker compose up -d        # Postgres + pgvector, sur localhost uniquement
```

La mémoire est **optionnelle** (activée si `DATABASE_URL` présente) avec repli
gracieux : un souci de base ne fait jamais échouer un appel. Le re-ranking
(cross-encoder) est désactivé par défaut — mesuré inutile à petite échelle,
activable par `RERANK=1`.

## Réputation et filtrage

Chaque numéro alimente une table de **réputation** (`phone_reputation`) : des
compteurs par classe (frauduleux / démarchage / légitime / inconnu), avec
distinction **automatique** (IA) et **manuelle** (humain, prioritaire). Donnée
globale et partagée : la réputation d'un arnaqueur profite à tous.

En début d'appel, si un numéro est déjà connu comme indésirable, l'agent en est
**averti** (vigilance accrue). Avec `AUTO_FILTER=1`, l'appel est même **raccroché
d'emblée**, sans solliciter le LLM (protection + économie de calcul). Désactivé
par défaut : l'humain reste juge.

## Couche agentique et MCP

Les capacités sont des **outils** typés (`callme.agent`) agissant sur une session
d'appel qui « classe en continu et s'arrête dès qu'elle a tranché » :

| Outil | Rôle |
|-------|------|
| `classifier` | classe l'appel et fige la décision |
| `raccrocher` | met fin à l'appel (gracieux hors fraude) |
| `chercher_souvenir` | interroge la mémoire RAG de l'appelant |
| `prendre_message` | note un message à transmettre |
| `demander_precision` | pose une question pour lever un doute |

En temps réel, c'est **Mistral** qui émet ces actions via sa sortie structurée
(parsée défensivement). Les mêmes outils sont exposés via un **serveur MCP**
(`callme.agent.mcp_server`, transport stdio ou SSE) : n'importe quel client
compatible peut piloter Callme — testé avec **Claude Desktop**.

```bash
pip install -e ".[agent]"
python -m callme.agent.mcp_server                 # stdio (client local)
MCP_TRANSPORT=sse python -m callme.agent.mcp_server   # SSE (client distant)
```

## Évaluation et garde-fous

Le système est **mesuré** et ses sorties **encadrées**.

```bash
python -m callme.eval.run_eval             # classification : exactitude, F1, confusion
python -m callme.eval.run_retrieval_eval   # récupération RAG : A/B re-ranking
```

- `callme.eval` : métriques pures (classification + récupération), harnais à
  prédicteur injecté, jeux de cas versionnés.
- `callme.guardrails` : protections pures et testées (ne jamais prononcer les
  métadonnées, raccrochage robuste, masquage RGPD), réutilisées par le serveur.

Exemple de boucle mesurée obtenue : un renforcement ciblé du prompt anti-fraude a
fait passer le **rappel fraude de 50 % à 88 %**, matrice de confusion sans
confusion grave — décision validée par l'éval, pas à l'intuition.

## Structure du dépôt

```
src/callme/
├── classification/   # parsing robuste de la sortie LLM -> décision typée
├── voip/             # conversions audio + serveur de streaming temps réel
├── pipeline/         # STT / LLM / TTS (intégration)
├── rag/              # mémoire (profil SQL + souvenirs pgvector) + réputation
├── eval/             # métriques, harnais, jeux de données, runners
├── guardrails.py     # garde-fous sur les sorties du LLM
└── agent/            # outils, session d'appel, serveur MCP
tests/                # 95 tests (unitaires + intégration)
docs/                 # architecture + 8 ADR
```

## Développement

Style imposé par **ruff** (lint + format), vérifié en CI et par les hooks
pre-commit. Tests **pytest** avec couverture. La CI GitHub Actions exécute
lint + format + tests sur Python 3.11 et 3.12, puis construit l'image Docker.
Le code de service ML (pipeline) et les runners live (GPU/base requis) sont
exclus du lint/couverture à dessein.

## Feuille de route

- [x] Pipeline VoIP temps réel + classification d'appels
- [x] Socle MLOps : structure, tests, CI/CD, Docker, ADR
- [x] RAG mémoire des appelants (profil + souvenirs)
- [x] Évaluation & garde-fous (harnais, métriques)
- [x] Couche agentique + MCP (outils, serveur, testé avec Claude Desktop)
- [x] Réputation des numéros + filtrage optionnel
- [ ] Outil `consulter_agenda` (Google Calendar)
- [ ] Application : pop-up réputation, classement manuel, toggle filtrage

## Licence

Apache-2.0.
