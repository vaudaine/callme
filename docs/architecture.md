# Architecture

## Vue d'ensemble

Callme répond aux appels entrants via une chaîne temps réel. L'appel arrive sur
un numéro qui le **renvoie** vers un fournisseur VoIP (Twilio), lequel diffuse
l'audio bidirectionnel au serveur via WebSocket (Media Streams). Le serveur fait
tourner le pipeline IA et renvoie la voix de l'assistant à l'appelant.

## Composants

### Serveur VoIP (`callme.voip`)
- Reçoit l'audio Twilio (µ-law 8 kHz), le convertit en float32 16 kHz pour le
  pipeline, et fait le chemin inverse pour la réponse (`callme.voip.audio`).
- Détecte la fin de parole (RMS + silence) et l'inactivité (raccrochage auto).
- Diffuse la transcription en direct aux applications connectées (flux texte
  léger), et la conversation complète en fin d'appel.

### Pipeline (`callme.pipeline`)
- STT : faster-whisper (large-v3, français).
- LLM : Mistral 7B (llama.cpp, CUDA).
- TTS : Kokoro (voix ff_siwis), en streaming phrase par phrase.

### Classification (`callme.classification`)
- Le LLM produit une phrase parlée puis un bloc de métadonnées après `###`
  (TYPE / INTERLOCUTEUR / OBJET / ACTION).
- `parse_llm_response` transforme cette sortie en objet typé `LLMResponse`,
  robuste aux formats imparfaits. La lecture TTS s'arrête au `###` pour ne
  jamais prononcer les métadonnées.

### Mémoire des appelants (`callme.rag`) — à venir
- Embeddings des transcriptions stockés dans Postgres + pgvector.
- À chaque appel, récupération des échanges passés avec le même appelant pour
  enrichir le contexte du LLM.

### Agent + MCP (`callme.agent`) — à venir
- Orchestration des outils (mémoire, calendrier, classification) exposés via le
  Model Context Protocol.

## Flux d'un tour de parole

1. L'appelant parle -> Twilio envoie l'audio -> conversion -> buffer.
2. Silence détecté -> STT -> texte.
3. Texte (+ contexte mémoire) -> LLM -> réponse + métadonnées.
4. Partie parlée -> TTS (streaming, arrêt au `###`) -> Twilio -> appelant.
5. Métadonnées -> décision (continuer / raccrocher) + diffusion aux apps.
6. Fin d'appel -> conversation complète -> historique (+ futur index mémoire).

## Sécurité & données

- Données d'appels sensibles -> hébergement Postgres en région UE (RGPD).
- Aucune donnée audio stockée sur le téléphone (flux texte uniquement).
- Garde-fous LLM (à venir) : non-divulgation, résistance aux manipulations.
