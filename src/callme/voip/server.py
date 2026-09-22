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
from xml.sax.saxutils import escape

import numpy as np
import uvicorn
from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import Response

from callme.agent import CallSession, drive_decision
from callme.auth import (
    authorize_ws,
    enroll_allowed,
    require_token,
)
from callme.auth import (
    redeem as auth_redeem,
)
from callme.auth import (
    refresh_loop as auth_refresh_loop,
)
from callme.auth import (
    setup as auth_setup,
)
from callme.auth_store import RedeemError
from callme.classification import parse_llm_response
from callme.guardrails import mask_phone as _mask
from callme.guardrails import strip_metadata
from callme.pipeline import create_pipeline_from_config
from callme.rag import caller_id, chunk_conversation
from callme.rag.arcep import is_arcep_demarchage_prefix
from callme.rag.profile import build_summary_prompt
from callme.rag.profile_store import CallerProfileStore
from callme.rag.reputation_store import PhoneReputationStore
from callme.rag.service import CallerMemory
from callme.rag.settings_store import UserSettingsStore
from callme.voip.audio import float16k_to_mulaw8k, mulaw8k_to_float16k, rms

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("voip")

# phonemizer (TTS) émet des avertissements bénins très verbeux (décompte de mots,
# bascule de langue sur les noms propres). On les masque pour garder un log lisible.
logging.getLogger("phonemizer").setLevel(logging.ERROR)

CONFIG_PATH = os.environ.get("CALLME_CONFIG", "config.yaml")

GREETING_TEXT = (
    "Bonjour, je prends les appels en ce moment. "
    "Qui êtes-vous et quel est l'objet de votre appel ?"
)

pipeline = None
greeting_audio = None  # audio du message d'accueil, pré-synthétisé au démarrage
memory = None  # mémoire des appelants (RAG) ; None si désactivée/indisponible
profiles = None  # fiches appelants (profil évolutif) ; None si indisponible
reputation = None  # réputation des numéros (compteurs par classe) ; None si indispo
settings = None  # réglages par utilisateur (filtrage auto) ; None si indispo

# Requête générique pour récupérer le contexte d'un appelant au tout début
# de l'appel (avant qu'il ait parlé) : on cherche son identité / motif habituel.
MEMORY_START_QUERY = "Qui est cet appelant et quel est l'objet habituel de ses appels ?"

# Clients "app" connectés en écoute du flux texte (transcription temps réel).
# Connexions LÉGÈRES : aucun audio, juste de petits messages JSON.
app_clients: set = set()

# -- Détection de fin de parole / inactivité --------------------------------
VOICE_THRESHOLD = 0.015
SILENCE_CHUNKS = 40  # ~0.8s, laisse le temps de finir ses phrases
INACTIVITY_TIMEOUT = 10.0  # raccroche après Ns sans aucune parole
MAX_SPEECH_DURATION = 30.0  # raccroche après Ns de parole ininterrompue (monologue)
GOODBYE_DELAY = (
    2.5  # laisse le temps à la phrase d'au revoir d'être jouée (raccrochage gracieux)
)
GOODBYE_TEXT = "Je vous remercie de votre appel. Au revoir."
# Le filtrage automatique est désormais une préférence PAR UTILISATEUR, lue dans
# la table user_settings à chaque appel (plus de réglage global d'environnement).
DEFAULT_OWNER = "default"  # mono-utilisateur pour l'instant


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


def _compose_context(profile: str, rag_context: str) -> str:
    """Assemble le contexte injecté : fiche appelant (profil) + souvenirs RAG."""
    parts = []
    if profile:
        parts.append(f"FICHE APPELANT (résumé fiable) : {profile}")
    if rag_context:
        parts.append(rag_context)
    return "\n\n".join(parts)


def _load_dotenv(path: str = ".env") -> None:
    """Charge un fichier .env dans l'environnement (sans écraser l'existant).

    Évite une dépendance à python-dotenv : lecture maison, tolérante.
    """
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline, greeting_audio
    _load_dotenv()
    log.info("Chargement du pipeline IA...")
    pipeline = create_pipeline_from_config(CONFIG_PATH)
    pipeline.load_all()
    greeting_audio = await pipeline.tts.synthesize(GREETING_TEXT)
    log.info("Pipeline prêt ✅ (accueil pré-synthétisé)")

    # Mémoire des appelants (RAG) : activée si DATABASE_URL est présente.
    # Repli gracieux : si le chargement échoue, le serveur continue SANS mémoire.
    global memory, profiles, reputation, settings
    if os.environ.get("DATABASE_URL"):
        try:
            memory = CallerMemory.from_env()
            log.info("🧠 Mémoire des appelants activée")
        except Exception as e:
            memory = None
            log.warning(f"Mémoire indisponible, on continue sans : {e}")
        try:
            profiles = CallerProfileStore.from_env()
            log.info("🗂️  Fiches appelants activées")
        except Exception as e:
            profiles = None
            log.warning(f"Fiches appelants indisponibles, on continue sans : {e}")
        try:
            reputation = PhoneReputationStore(os.environ["DATABASE_URL"])
            reputation.ensure_table()
            log.info("📊 Réputation des numéros activée")
        except Exception as e:
            reputation = None
            log.warning(f"Réputation indisponible, on continue sans : {e}")
        try:
            settings = UserSettingsStore(os.environ["DATABASE_URL"])
            settings.ensure_table()
            log.info("⚙️  Réglages utilisateur activés")
        except Exception as e:
            settings = None
            log.warning(f"Réglages indisponibles, on continue sans : {e}")
        try:
            auth_setup()  # crée app_users/enrollment_codes + charge le cache
            log.info("🔐 Authentification par token activée")
        except Exception as e:
            log.warning(f"Auth indisponible au démarrage, on réessaiera : {e}")
    else:
        log.info("Mémoire des appelants désactivée (pas de DATABASE_URL)")
    # Rafraîchissement périodique du cache de tokens (survit aux hoquets DB).
    auth_task = asyncio.create_task(auth_refresh_loop())
    yield
    auth_task.cancel()
    pipeline.unload_all()


app = FastAPI(title="Callme VoIP Server", lifespan=lifespan)


@app.post("/voice")
async def voice_webhook(request: Request) -> Response:
    """Webhook Twilio : renvoie le TwiML qui ouvre le flux WebSocket.

    On transmet le numéro de l'appelant (``From``) au flux via un ``<Parameter>``,
    pour pouvoir l'identifier et retrouver sa mémoire.
    """
    host = request.headers.get("host")
    form = await request.form()
    from_number = escape(str(form.get("From", "")))
    twiml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Response>\n"
        "    <Connect>\n"
        f'        <Stream url="wss://{host}/twilio-stream">\n'
        f'            <Parameter name="from" value="{from_number}" />\n'
        "        </Stream>\n"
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
    caller_phone = ""  # numéro de l'appelant (depuis le Parameter Twilio)
    caller_profile = ""  # fiche persistante de l'appelant (profil évolutif)
    audio_buffer: list[np.ndarray] = []
    in_speech = False
    speech_start = 0.0  # horodatage du début de la prise de parole en cours
    silence_count = 0
    speaking = False
    should_hangup = False
    reputation_recorded = False  # réputation comptée une seule fois par appel

    # Accumulation de toute la conversation pour l'historique
    conversation: list[dict] = []
    last_call_info = {
        "call_type": "inconnu",
        "interlocuteur": "inconnu",
        "objet": "inconnu",
    }
    call_end_sent = False
    last_voice_time = time.time()

    # Session d'agent : autorité unique de décision pour cet appel.
    # La recherche de souvenirs est injectée (RAG), filtrée par l'appelant courant.
    def _session_memory_search(query: str) -> list[str]:
        if memory and caller_phone:
            try:
                cid = caller_id(caller_phone, None)
                return memory.retrieve(cid, query, top_k=3)
            except Exception:
                return []
        return []

    session = CallSession(memory_search=_session_memory_search)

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

    async def hangup(graceful: bool = False) -> None:
        if graceful:
            # Laisse la dernière phrase (au revoir) finir de jouer avant de
            # fermer. On n'envoie PAS 'clear' (qui couperait l'audio en file).
            await asyncio.sleep(GOODBYE_DELAY)
        else:
            # Coupure nette : on jette l'audio en file et on ferme tout de suite
            # (cas fraude, monologue, inactivité).
            await ws.send_text(json.dumps({"event": "clear", "streamSid": stream_sid}))
        await ws.close()

    async def handle_turn(audio: np.ndarray) -> None:
        nonlocal should_hangup, reputation_recorded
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

            speakable = strip_metadata(full_text)
            if len(speakable) < len(full_text):
                hash_seen = True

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

            # VRAI RAG : on récupère les souvenirs pertinents pour CE que vient
            # de dire l'appelant (requête = sa phrase), et on les combine avec la
            # fiche appelant, puis on injecte AVANT que le LLM ne réponde.
            if memory and caller_phone and text.strip():
                try:
                    cid = caller_id(caller_phone, None)
                    if cid:
                        recalled = memory.recall(cid, text)
                        rag_ctx = recalled["context"] if recalled else ""
                        combined = _compose_context(caller_profile, rag_ctx)
                        if combined:
                            pipeline.llm.call_context = combined
                            preview = _mask(combined.replace("\n", " "))
                            log.info(f"   ↳ souvenirs (tour) : {preview[:200]}…")
                except Exception as e:
                    log.warning(f"Récupération mémoire (tour) échouée : {e}")

        async def on_response_chunk(token: str) -> None:
            response_tokens.append(token)
            await speak_streaming("".join(response_tokens))

        async def on_audio_chunk(audio_chunk: np.ndarray) -> None:
            pass  # on gère nous-mêmes le TTS dans speak_streaming

        try:
            await pipeline.process_turn_streaming(
                audio,
                on_transcript=on_transcript,
                on_response_chunk=on_response_chunk,
                on_audio_chunk=on_audio_chunk,
            )
        except Exception as e:
            # Garde-fou : un échec du LLM (ex. contexte saturé) ne doit jamais
            # faire planter l'appel. On clôt proprement plutôt que de crasher.
            log.error(f"Génération impossible (contexte saturé ?) : {e}")
            await speak_streaming(
                "Je suis désolé, je dois vous laisser. Au revoir.", final=True
            )
            should_hangup = True
            return

        raw = "".join(response_tokens)
        if not raw.strip():
            # Transcription vide : le pipeline a court-circuité (bruit/souffle
            # filtré par le VAD, aucune parole réelle). Ce n'est pas un vrai tour :
            # on n'émet ni réponse, ni classification fantôme, ni décision. Sans
            # ce garde-fou, chaque bruit bref déclenchait un tour « inconnu » à
            # vide, en boucle.
            return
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

        # Outil émis par le modèle : prise de message à transmettre.
        if r.message:
            from callme.agent import dispatch as _dispatch

            _dispatch(session, "prendre_message", {"texte": r.message})
            log.info(f"📨 Message pris : {r.message}")
            await broadcast_to_apps(
                {
                    "type": "message",
                    "interlocuteur": r.interlocuteur,
                    "texte": r.message,
                }
            )

        # Outil émis par le modèle : demande de rendez-vous à transmettre.
        if r.rendezvous:
            from callme.agent import dispatch as _dispatch

            _dispatch(session, "proposer_rendez_vous", {"details": r.rendezvous})
            log.info(f"📅 Rendez-vous demandé : {r.rendezvous}")
            await broadcast_to_apps(
                {
                    "type": "rendezvous",
                    "interlocuteur": r.interlocuteur,
                    "details": r.rendezvous,
                }
            )

        # La décision transite par l'agent : la CallSession est l'autorité unique.
        # classifier (type) + raccrocher (signal de fin) -> session.should_hangup
        session.caller_id = caller_id(caller_phone, None) if caller_phone else None
        if drive_decision(
            session, r.call_type.value, end_call=r.should_hangup, objet=r.objet
        ):
            log.info("📴 Raccrochage automatique (décision agent)")
            should_hangup = True
            # Hors fraude : si l'assistant n'a rien dit ce tour, on glisse un
            # au revoir pour ne pas couper sèchement.
            if session.call_type != "frauduleux" and not r.spoken.strip():
                try:
                    bye = await pipeline.tts.synthesize(GOODBYE_TEXT)
                    await send_audio_to_caller(bye)
                except Exception as e:
                    log.warning(f"Au revoir TTS échoué : {e}")

        # Réputation du numéro : on compte la classe décidée (hors "inconnu"),
        # une seule fois par appel (au moment où l'agent tranche).
        if (
            reputation
            and caller_phone
            and session.is_decided()
            and not reputation_recorded
            and r.call_type.value != "inconnu"
        ):
            try:
                reputation.bump(caller_phone, r.call_type.value)
                reputation_recorded = True
                log.info(f"📊 Réputation : +1 {r.call_type.value} pour ce numéro")
            except Exception as e:
                log.warning(f"Réputation non enregistrée : {e}")

    try:
        while True:
            raw = await ws.receive_text()
            data = json.loads(raw)
            event = data.get("event")

            if event == "start":
                stream_sid = data["start"]["streamSid"]
                caller_phone = data["start"].get("customParameters", {}).get("from", "")
                log.info(
                    f"Stream démarré : {stream_sid} | appelant : {_mask(caller_phone) if caller_phone else '?'}"
                )

                # Pré-filtrage par réputation : si ce numéro est déjà connu comme
                # indésirable, on en avertit l'agent (vigilance accrue). Si le
                # filtrage automatique est activé (AUTO_FILTER=1), on raccroche
                # même d'emblée, sans solliciter le LLM.
                prefilter_note = ""
                if caller_phone and reputation:
                    try:
                        # Préférence de filtrage de l'utilisateur (table user_settings).
                        auto_filter = False
                        if settings:
                            auto_filter = settings.get(DEFAULT_OWNER).auto_filter
                        rep = reputation.get(caller_phone)

                        # Signal structurel : préfixe ARCEP réservé au démarchage
                        # (NPV). Tranche dès le premier appel, sans historique.
                        structural_verdict = (
                            "demarchage"
                            if is_arcep_demarchage_prefix(caller_phone)
                            else None
                        )

                        # Pousse la réputation à l'app (pop-up + classement manuel).
                        await broadcast_to_apps(
                            {
                                "type": "call_start",
                                "phone": caller_phone,
                                "percentages": rep.percentages(),
                                "dominant": rep.dominant(),
                                "total": rep.total_auto() + rep.total_manual(),
                            }
                        )

                        if rep.should_block(
                            auto_filter=auto_filter,
                            structural_verdict=structural_verdict,
                        ):
                            verdict = rep.prefilter_verdict(
                                structural_verdict=structural_verdict
                            )
                            log.info(
                                f"🚫 Filtrage auto : « {verdict} » → raccrochage immédiat"
                            )
                            await hangup()
                            break
                        verdict = rep.prefilter_verdict(
                            structural_verdict=structural_verdict
                        )
                        if verdict:
                            from_history = rep.prefilter_verdict() is not None
                            source = (
                                "d'appels précédents"
                                if from_history
                                else "d'un préfixe ARCEP réservé au démarchage (NPV)"
                            )
                            log.info(
                                f"⚠️  Réputation : numéro classé « {verdict} » "
                                f"(source : {source})"
                            )
                            prefilter_note = (
                                f"ATTENTION : ce numéro a été classé « {verdict} » sur la "
                                f"base {source}. Sois particulièrement vigilant."
                            )
                    except Exception as e:
                        log.warning(f"Lecture réputation échouée : {e}")

                # Mémoire : on charge la FICHE de l'appelant (profil, fiable) et
                # ses souvenirs RAG, et on injecte les deux. C'est le LLM qui
                # salue naturellement. La récupération RAG fine, pilotée par la
                # question, se fait ensuite à chaque tour.
                if caller_phone:
                    cid = caller_id(caller_phone, None)
                    if cid:
                        # 1) Fiche appelant (profil persistant)
                        if profiles:
                            try:
                                caller_profile = profiles.get(cid) or ""
                                if caller_profile:
                                    log.info(f"🗂️  Fiche trouvée pour {_mask(cid)}")
                            except Exception as e:
                                log.warning(f"Lecture fiche échouée : {e}")
                        # 2) Souvenirs RAG (requête générique au tout début)
                        rag_ctx = ""
                        if memory:
                            try:
                                recalled = memory.recall(cid, MEMORY_START_QUERY)
                                if recalled:
                                    rag_ctx = recalled["context"]
                                    log.info(
                                        f"🧠 Appelant reconnu — souvenirs injectés ({_mask(cid)})"
                                    )
                            except Exception as e:
                                log.warning(f"Récupération mémoire échouée : {e}")
                        # 3) Injection combinée (+ avertissement réputation)
                        combined = _compose_context(caller_profile, rag_ctx)
                        if prefilter_note:
                            combined = (
                                f"{prefilter_note}\n\n{combined}"
                                if combined
                                else prefilter_note
                            )
                        if combined:
                            pipeline.llm.reset_conversation(extra_context=combined)
                            preview = _mask(combined.replace("\n", " "))
                            log.info(f"   ↳ contexte : {preview[:300]}…")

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
                    if not in_speech:
                        speech_start = time.time()  # début d'une prise de parole
                    last_voice_time = time.time()
                    in_speech = True
                    silence_count = 0
                    audio_buffer.append(samples)
                    # Garde-fou : monologue ininterrompu trop long -> raccrochage
                    if time.time() - speech_start > MAX_SPEECH_DURATION:
                        log.info("🗣️ Monologue prolongé → raccrochage")
                        await hangup()
                        break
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
                            # Gracieux (laisse l'au revoir finir) sauf pour la fraude.
                            await hangup(graceful=session.call_type != "frauduleux")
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

        # Indexation dans la mémoire : on identifie l'appelant par son numéro
        # (prioritaire) ou son nom déclaré. Sans aucun des deux : on n'indexe pas.
        if memory and conversation:
            cid = caller_id(caller_phone, last_call_info["interlocuteur"])
            if cid:
                try:
                    records = chunk_conversation(
                        conversation,
                        caller_id=cid,
                        call_type=last_call_info["call_type"],
                        interlocuteur=last_call_info["interlocuteur"],
                        objet=last_call_info["objet"],
                    )
                    n = memory.index_records(records)
                    log.info(f"🧠 {n} souvenir(s) mémorisé(s) pour {_mask(cid)}")
                except Exception as e:
                    log.warning(f"Indexation mémoire échouée : {e}")
            else:
                log.info("Appelant non identifiable — pas de mémorisation")

        # Mise à jour de la FICHE appelant (profil évolutif) : on demande au LLM
        # un résumé court à partir de la fiche précédente + ce nouvel appel.
        if profiles and conversation:
            cid = caller_id(caller_phone, last_call_info["interlocuteur"])
            if cid:
                try:
                    previous = profiles.get(cid)
                    summary_prompt = build_summary_prompt(
                        previous, conversation, last_call_info["interlocuteur"]
                    )
                    summary = pipeline.llm.complete(summary_prompt)
                    if summary:
                        profiles.upsert(cid, summary)
                        log.info(f"🗂️  Fiche mise à jour pour {_mask(cid)}")
                except Exception as e:
                    log.warning(f"Mise à jour fiche échouée : {e}")

        log.info("Session VoIP terminée")
        log.info("=" * 50)


@app.websocket("/app-stream")
async def app_stream(ws: WebSocket) -> None:
    """Canal LÉGER texte-seul pour l'app : transcription en direct (aucun audio).

    L'app se connecte à wss://<serveur>/app-stream avec un en-tête
    Authorization: Bearer <token> (ou ?token=... en repli).
    """
    if await authorize_ws(ws) is None:
        await ws.close(code=1008)  # token invalide/manquant → handshake rejeté
        return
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


@app.post("/enroll")
async def enroll(body: dict, request: Request) -> dict:
    """Échange un code d'enrôlement (usage unique, 15 min) contre un token.

    Non authentifié (c'est l'amorçage), mais rate-limité par IP. Le vrai token
    n'est renvoyé qu'ici, une seule fois ; l'app le stocke pour ses requêtes.
    """
    ip = request.client.host if request.client else "?"
    if not enroll_allowed(ip):
        raise HTTPException(
            status_code=429, detail="trop de tentatives, réessaie plus tard"
        )
    code = str(body.get("code", "")).strip()
    if not code:
        raise HTTPException(status_code=400, detail="code manquant")
    try:
        token = await auth_redeem(code)
    except RedeemError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"token": token}


# ---------------------------------------------------------------------------
#  API pour l'application : réputation et réglages
# ---------------------------------------------------------------------------
@app.get("/reputation/{phone}")
async def get_reputation(phone: str, _: str = Depends(require_token)) -> dict:
    """Réputation d'un numéro : compteurs, pourcentages, classe dominante.

    Alimente le pop-up de l'app (avertir le destinataire).
    """
    if not reputation:
        return {"error": "réputation indisponible"}
    rep = reputation.get(phone)
    return {
        "phone": rep.phone,
        "auto": rep.auto,
        "manual": rep.manual,
        "total_auto": rep.total_auto(),
        "total_manual": rep.total_manual(),
        "percentages": rep.percentages(),
        "dominant": rep.dominant(),
    }


@app.post("/reputation/{phone}")
async def classify_reputation(
    phone: str, body: dict, _: str = Depends(require_token)
) -> dict:
    """Classement MANUEL d'un numéro par l'utilisateur (bouton de l'app).

    Corps attendu : ``{"classe": "frauduleux|demarchage|legitime|inconnu"}``.
    """
    if not reputation:
        return {"error": "réputation indisponible"}
    classe = (body or {}).get("classe", "")
    # Classement manuel = choix unique et idempotent (on fixe, on n'incrémente pas).
    reputation.set_manual(phone, classe)
    rep = reputation.get(phone)
    return {"ok": True, "phone": rep.phone, "manual": rep.manual}


@app.get("/settings")
async def get_settings(_: str = Depends(require_token)) -> dict:
    """Réglages de l'utilisateur (filtrage auto)."""
    if not settings:
        return {"auto_filter": False, "persisted": False}
    s = settings.get(DEFAULT_OWNER)
    return {"auto_filter": s.auto_filter, "persisted": True}


@app.post("/settings")
async def update_settings(body: dict, _: str = Depends(require_token)) -> dict:
    """Met à jour les réglages (interrupteur de l'app).

    Corps attendu : ``{"auto_filter": true|false}``.
    """
    if not settings:
        return {"error": "réglages indisponibles"}
    auto_filter = bool((body or {}).get("auto_filter", False))
    s = settings.set_auto_filter(auto_filter, DEFAULT_OWNER)
    return {"ok": True, "auto_filter": s.auto_filter}


if __name__ == "__main__":
    uvicorn.run("callme.voip.server:app", host="0.0.0.0", port=8080, log_level="info")
