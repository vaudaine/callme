"""Serveur VoIP — Twilio Media Streams (classification + raccrochage auto).

L'IA répond à de vrais appels. À chaque tour, le LLM produit une phrase parlée,
un délimiteur ``###``, puis des métadonnées (TYPE / INTERLOCUTEUR / OBJET /
ACTION). Le serveur sépare la phrase (-> TTS, en streaming, arrêt au ``#``) des
métadonnées (-> classification + apps), et raccroche si demandé ou sur inactivité.

Lancer :  uvicorn callme.voip.server:app --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager

import numpy as np
import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response

from callme.classification import parse_llm_response
from callme.pipeline import create_pipeline_from_config
from callme.voip.audio import float16k_to_mulaw8k, mulaw8k_to_float16k, rms

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("voip")

CONFIG_PATH = os.environ.get("CALLME_CONFIG", "config.yaml")

GREETING_TEXT = (
    "Bonjour, je prends les appels en ce moment. "
    "Qui êtes-vous et quel est l'objet de votre appel ?"
)

pipeline = None
greeting_audio = None  # audio du message d'accueil, pré-synthétisé au démarrage

# Clients "app" connectés en écoute du flux texte (transcription temps réel).
# Connexions LÉGÈRES : aucun audio, juste de petits messages JSON.
app_clients: set = set()

# -- Détection de fin de parole / inactivité --------------------------------
VOICE_THRESHOLD = 0.015
SILENCE_CHUNKS = 40  # ~0.8s, laisse le temps de finir ses phrases
INACTIVITY_TIMEOUT = 10.0  # raccroche après Ns sans aucune parole


async def broadcast_to_apps(message: dict) -> None:
    """Envoie un petit message JSON texte à toutes les apps connectées."""
    if not app_clients:
        return
    payload = json.dumps(message, ensure_ascii=False)
    dead = []
    for client in app_clients:
        try:
            await client.send_text(payload)
        except Exception:
            dead.append(client)
    for d in dead:
        app_clients.discard(d)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline, greeting_audio
    log.info("Chargement du pipeline IA...")
    pipeline = create_pipeline_from_config(CONFIG_PATH)
    pipeline.load_all()
    greeting_audio = await pipeline.tts.synthesize(GREETING_TEXT)
    log.info("Pipeline prêt ✅ (accueil pré-synthétisé)")
    yield
    pipeline.unload_all()


app = FastAPI(title="Callme VoIP Server", lifespan=lifespan)


@app.post("/voice")
async def voice_webhook(request: Request) -> Response:
    """Webhook Twilio : renvoie le TwiML qui ouvre le flux WebSocket."""
    host = request.headers.get("host")
    twiml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Response>\n"
        "    <Connect>\n"
        f'        <Stream url="wss://{host}/twilio-stream" />\n'
        "    </Connect>\n"
        "</Response>"
    )
    return Response(content=twiml, media_type="application/xml")


@app.websocket("/twilio-stream")
async def twilio_stream(ws: WebSocket) -> None:
    await ws.accept()
    log.info("=" * 50)
    log.info("Nouvel appel Twilio")

    pipeline.new_call()

    stream_sid = None
    audio_buffer: list[np.ndarray] = []
    in_speech = False
    silence_count = 0
    speaking = False
    should_hangup = False

    # Accumulation de toute la conversation pour l'historique
    conversation: list[dict] = []
    last_call_info = {
        "call_type": "inconnu",
        "interlocuteur": "inconnu",
        "objet": "inconnu",
    }
    call_end_sent = False
    last_voice_time = time.time()

    async def send_audio_to_caller(audio: np.ndarray) -> None:
        nonlocal speaking, last_voice_time
        speaking = True
        chunk = 320  # 20ms à 16kHz
        for i in range(0, len(audio), chunk):
            seg = audio[i : i + chunk]
            payload = float16k_to_mulaw8k(seg)
            await ws.send_text(
                json.dumps(
                    {
                        "event": "media",
                        "streamSid": stream_sid,
                        "media": {"payload": payload},
                    }
                )
            )
            await asyncio.sleep(0.018)
        speaking = False
        last_voice_time = (
            time.time()
        )  # le compte d'inactivité repart après qu'on a parlé

    async def hangup() -> None:
        await ws.send_text(json.dumps({"event": "clear", "streamSid": stream_sid}))
        await ws.close()

    async def handle_turn(audio: np.ndarray) -> None:
        nonlocal should_hangup
        response_tokens: list[str] = []

        # spoken_cursor = nb de caractères parlés déjà dits ; hash_seen = '#' atteint
        spoken_cursor = 0
        hash_seen = False

        async def speak_streaming(full_text: str, final: bool = False) -> None:
            """Lit la réponse au fil de l'eau, phrase par phrase, et s'ARRÊTE
            dès qu'un '#' apparaît (délimiteur des métadonnées)."""
            nonlocal spoken_cursor, hash_seen
            if hash_seen:
                return

            cut = full_text.find("#")
            if cut != -1:
                speakable = full_text[:cut]
                hash_seen = True
            else:
                speakable = full_text

            pending = speakable[spoken_cursor:]
            if not pending.strip():
                spoken_cursor = len(speakable)
                return

            if hash_seen or final:
                chunk = pending.strip()
                if chunk:
                    audio_out = await pipeline.tts.synthesize(chunk)
                    await send_audio_to_caller(audio_out)
                spoken_cursor = len(speakable)
            else:
                # Phrases complètes (. ! ? …), ou virgule si déjà assez de texte
                # (démarrage de la voix plus tôt -> latence réduite).
                matches = list(re.finditer(r"[.!?…](\s|$)", pending))
                if not matches and len(pending) >= 40:
                    matches = list(re.finditer(r",\s", pending))
                if matches:
                    end = matches[-1].end()
                    chunk = pending[:end].strip()
                    if chunk:
                        audio_out = await pipeline.tts.synthesize(chunk)
                        await send_audio_to_caller(audio_out)
                    spoken_cursor += end

        async def on_transcript(text: str) -> None:
            log.info(f'🎤 Appelant  : "{text}"')
            conversation.append({"speaker": "caller", "text": text})
            await broadcast_to_apps(
                {"type": "transcript", "speaker": "caller", "text": text}
            )

        async def on_response_chunk(token: str) -> None:
            response_tokens.append(token)
            await speak_streaming("".join(response_tokens))

        async def on_audio_chunk(audio_chunk: np.ndarray) -> None:
            pass  # on gère nous-mêmes le TTS dans speak_streaming

        await pipeline.process_turn_streaming(
            audio,
            on_transcript=on_transcript,
            on_response_chunk=on_response_chunk,
            on_audio_chunk=on_audio_chunk,
        )

        raw = "".join(response_tokens)
        await speak_streaming(raw, final=True)  # vide la dernière phrase avant '#'

        r = parse_llm_response(raw)
        log.info(f'🤖 Assistant : "{r.spoken}"')
        log.info(
            f"   type={r.call_type.value} | interlocuteur={r.interlocuteur} | "
            f"objet={r.objet} | action={r.action.value}"
        )

        await ws.send_text(
            json.dumps(
                {
                    "event": "call_info",
                    "type": r.call_type.value,
                    "interlocuteur": r.interlocuteur,
                    "objet": r.objet,
                }
            )
        )

        # Mémorise la dernière classification connue (pour l'historique)
        last_call_info["call_type"] = r.call_type.value
        last_call_info["interlocuteur"] = r.interlocuteur
        last_call_info["objet"] = r.objet

        await broadcast_to_apps(
            {
                "type": "call_info",
                "call_type": r.call_type.value,
                "interlocuteur": r.interlocuteur,
                "objet": r.objet,
            }
        )
        if r.spoken:
            conversation.append({"speaker": "assistant", "text": r.spoken})
            await broadcast_to_apps(
                {"type": "transcript", "speaker": "assistant", "text": r.spoken}
            )

        # (Plus de synthèse de la réponse complète ici : déjà lue en streaming.)

        if r.should_hangup:
            log.info("📴 Raccrochage automatique (décision IA)")
            should_hangup = True

    try:
        while True:
            raw = await ws.receive_text()
            data = json.loads(raw)
            event = data.get("event")

            if event == "start":
                stream_sid = data["start"]["streamSid"]
                log.info(f"Stream démarré : {stream_sid}")
                audio = greeting_audio
                if audio is None:
                    audio = await pipeline.tts.synthesize(GREETING_TEXT)
                await send_audio_to_caller(audio)

            elif event == "media":
                if speaking:
                    continue
                samples = mulaw8k_to_float16k(data["media"]["payload"])
                energy = rms(samples)

                if energy > VOICE_THRESHOLD:
                    last_voice_time = time.time()
                    in_speech = True
                    silence_count = 0
                    audio_buffer.append(samples)
                elif in_speech:
                    silence_count += 1
                    audio_buffer.append(samples)
                    if silence_count >= SILENCE_CHUNKS:
                        full = np.concatenate(audio_buffer)
                        audio_buffer = []
                        in_speech = False
                        silence_count = 0
                        await handle_turn(full)
                        if should_hangup:
                            await hangup()
                            break
                elif time.time() - last_voice_time > INACTIVITY_TIMEOUT:
                    log.info("⏱️ Inactivité prolongée → raccrochage")
                    await hangup()
                    break

            elif event == "stop":
                log.info("Appel terminé par Twilio")
                break

    except WebSocketDisconnect:
        log.info("Déconnexion Twilio")
    except Exception as e:
        log.error(f"Erreur : {e}", exc_info=True)
    finally:
        if not call_end_sent:
            call_end_sent = True
            log.info(
                f"📝 Fin d'appel — {len(conversation)} lignes envoyées à l'historique"
            )
            await broadcast_to_apps(
                {
                    "type": "call_end",
                    "call_type": last_call_info["call_type"],
                    "interlocuteur": last_call_info["interlocuteur"],
                    "objet": last_call_info["objet"],
                    "conversation": conversation,
                }
            )
        log.info("Session VoIP terminée")
        log.info("=" * 50)


@app.websocket("/app-stream")
async def app_stream(ws: WebSocket) -> None:
    """Canal LÉGER texte-seul pour l'app : transcription en direct (aucun audio).

    L'app se connecte à ws://<serveur>:8080/app-stream.
    """
    await ws.accept()
    app_clients.add(ws)
    log.info(f"App connectée au flux texte ({len(app_clients)} client(s))")
    try:
        await ws.send_text(json.dumps({"type": "status", "value": "connecté"}))
        while True:
            await ws.receive_text()  # ping/keepalive éventuel, ignoré
    except WebSocketDisconnect:
        pass
    except Exception as e:
        log.error(f"Erreur app-stream : {e}")
    finally:
        app_clients.discard(ws)
        log.info(f"App déconnectée du flux texte ({len(app_clients)} client(s))")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "pipeline_ready": pipeline is not None}


if __name__ == "__main__":
    uvicorn.run("callme.voip.server:app", host="0.0.0.0", port=8080, log_level="info")
