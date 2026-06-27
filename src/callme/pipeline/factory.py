import asyncio
import numpy as np
from .stt.base import BaseSTT
from .llm.base import BaseLLM
from .tts.base import BaseTTS


class AssistantPipeline:
    """
    Orchestre le pipeline complet : STT → LLM → TTS.

    Cette classe ne connaît QUE les interfaces de base.
    Elle fonctionne avec n'importe quelle combinaison de modèles
    tant qu'ils implémentent BaseSTT, BaseLLM, BaseTTS.
    """

    def __init__(self, stt: BaseSTT, llm: BaseLLM, tts: BaseTTS, sample_rate: int = 16000):
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.sample_rate = sample_rate

    def load_all(self):
        """Charge tous les modèles en mémoire."""
        print("=== Chargement des modèles ===")
        self.stt.load()
        self.llm.load()
        self.tts.load()
        print("=== Tous les modèles sont prêts ===\n")

    def unload_all(self):
        """Libère tous les modèles."""
        self.stt.unload()
        self.llm.unload()
        self.tts.unload()

    def new_call(self):
        """Réinitialise le contexte pour un nouvel appel."""
        self.llm.reset_conversation()
        print("[Pipeline] Nouvel appel — contexte réinitialisé")

    async def process_turn(self, audio: np.ndarray) -> np.ndarray:
        """
        Traite UN tour de parole complet (mode simple, sans streaming).

        Args:
            audio: audio de l'appelant (numpy float32)

        Returns:
            Audio de la réponse (numpy float32)
        """
        # 1. Transcription
        print("[Pipeline] Transcription...")
        user_text = await self.stt.transcribe(audio, self.sample_rate)
        print(f"[Pipeline] Appelant : {user_text}")

        if not user_text.strip():
            return np.array([], dtype=np.float32)

        # 2. Génération de réponse
        print("[Pipeline] Génération de la réponse...")
        response_text = await self.llm.generate(user_text)
        print(f"[Pipeline] Assistant : {response_text}")

        # 3. Synthèse vocale
        print("[Pipeline] Synthèse vocale...")
        audio_response = await self.tts.synthesize(response_text)

        return audio_response

    async def process_turn_streaming(
        self,
        audio: np.ndarray,
        on_transcript: callable = None,
        on_response_chunk: callable = None,
        on_audio_chunk: callable = None,
    ):
        """
        Traite UN tour de parole en streaming bout-en-bout.
        Démarre le TTS dès les premiers tokens du LLM.
        Latence ~2x plus faible que process_turn().

        Args:
            audio             : audio de l'appelant
            on_transcript     : callback(str) appelé avec la transcription
            on_response_chunk : callback(str) appelé à chaque token LLM
            on_audio_chunk    : callback(np.ndarray) appelé à chaque chunk audio
        """
        # 1. Transcription (pas encore streamable facilement avec Whisper)
        user_text = await self.stt.transcribe(audio, self.sample_rate)
        print(f"[Pipeline] Appelant : {user_text}")

        if not user_text.strip():
            return

        if on_transcript:
            await on_transcript(user_text)

        # 2 + 3. LLM stream → TTS stream en pipeline
        # On crée une queue pour connecter LLM et TTS
        text_queue = asyncio.Queue()

        async def llm_to_queue():
            """Produit des tokens LLM et les met dans la queue."""
            async for token in self.llm.generate_stream(user_text):
                if on_response_chunk:
                    await on_response_chunk(token)
                await text_queue.put(token)
            await text_queue.put(None)  # Signal de fin

        async def queue_to_tts():
            """Consomme la queue et envoie vers TTS."""
            async def token_generator():
                while True:
                    token = await text_queue.get()
                    if token is None:
                        return
                    yield token

            async for audio_chunk in self.tts.synthesize_stream(token_generator()):
                if on_audio_chunk:
                    await on_audio_chunk(audio_chunk)

        # Lance LLM et TTS en parallèle
        await asyncio.gather(llm_to_queue(), queue_to_tts())


# ============================================================
#  FACTORY — crée le pipeline depuis config.yaml
# ============================================================

def create_pipeline_from_config(config_path: str = "config.yaml") -> AssistantPipeline:
    """
    Lit config.yaml et instancie les bons modules.
    C'est ici qu'on branche les implémentations concrètes.
    """
    import yaml
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # --- STT ---
    stt_config = config["stt"]
    if stt_config["provider"] == "faster_whisper":
        from .stt.faster_whisper import FasterWhisperSTT
        stt = FasterWhisperSTT(
            model_size=stt_config["model_size"],
            device=stt_config["device"],
            language=stt_config["language"],
            vad_filter=stt_config["vad_filter"]
        )
    # elif stt_config["provider"] == "vosk":
    #     from stt.vosk import VoskSTT
    #     stt = VoskSTT(...)
    else:
        raise ValueError(f"STT provider inconnu : {stt_config['provider']}")

    # --- LLM ---
    llm_config = config["llm"]
    if llm_config["provider"] == "mistral":
        from .llm.mistral import MistralLLM
        llm = MistralLLM(
            model_path=llm_config["model_path"],
            system_prompt=llm_config["system_prompt"],
            n_gpu_layers=llm_config["n_gpu_layers"],
            n_ctx=llm_config["n_ctx"],
            max_tokens=llm_config["max_tokens"],
            temperature=llm_config["temperature"],
            max_history_turns=llm_config.get("max_history_turns", 6)
        )
    # elif llm_config["provider"] == "phi3":
    #     from llm.phi3 import Phi3LLM
    #     llm = Phi3LLM(...)
    else:
        raise ValueError(f"LLM provider inconnu : {llm_config['provider']}")

    # --- TTS ---
    tts_config = config["tts"]
    if tts_config["provider"] == "f5tts":
        from .tts.f5tts import F5TTS
        tts = F5TTS(
            reference_audio=tts_config["reference_audio"],
            reference_text=tts_config["reference_text"],
            speed=tts_config["speed"],
            device=tts_config["device"]
        )
    elif tts_config["provider"] == "kokoro":
        from .tts.kokoro import KokoroTTS
        tts = KokoroTTS(
            voice=tts_config["voice"],
            speed=tts_config["speed"],
            device=tts_config["device"]
        )
    else:
        raise ValueError(f"TTS provider inconnu : {tts_config['provider']}")

    return AssistantPipeline(
        stt=stt,
        llm=llm,
        tts=tts,
        sample_rate=config["audio"]["sample_rate"]
    )
