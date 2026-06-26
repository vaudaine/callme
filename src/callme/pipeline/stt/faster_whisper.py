import numpy as np
from typing import AsyncGenerator
from faster_whisper import WhisperModel
from .base import BaseSTT


class FasterWhisperSTT(BaseSTT):
    """
    Implémentation STT basée sur faster-whisper.
    Installe avec : pip install faster-whisper
    """

    def __init__(self, model_size: str, device: str, language: str, vad_filter: bool):
        self.model_size = model_size
        self.device = device
        self.language = language
        self.vad_filter = vad_filter
        self.model = None

    def load(self) -> None:
        print(f"[STT] Chargement faster-whisper {self.model_size} sur {self.device}...")
        self.model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type="float16" if self.device == "cuda" else "int8"
        )
        print("[STT] Modèle chargé ✅")

    def unload(self) -> None:
        self.model = None
        print("[STT] Modèle déchargé")

    async def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        """Transcription d'un audio complet."""
        if self.model is None:
            raise RuntimeError("Modèle non chargé. Appelle load() d'abord.")

        # faster-whisper attend du float32 normalisé entre -1 et 1
        audio_f32 = audio.astype(np.float32)
        if audio_f32.max() > 1.0:
            audio_f32 = audio_f32 / 32768.0  # conversion depuis int16

        segments, info = self.model.transcribe(
            audio_f32,
            language=self.language,
            vad_filter=self.vad_filter,
            vad_parameters={"min_silence_duration_ms": 500}
        )

        # Concatène tous les segments
        text = " ".join(segment.text.strip() for segment in segments)
        return text.strip()

    async def transcribe_stream(
        self, audio_chunks: AsyncGenerator[np.ndarray, None], sample_rate: int
    ) -> AsyncGenerator[str, None]:
        """
        Transcription en streaming.
        Accumule les chunks et transcrit par fenêtres glissantes.
        """
        if self.model is None:
            raise RuntimeError("Modèle non chargé.")

        buffer = np.array([], dtype=np.float32)
        window_size = sample_rate * 3  # fenêtre de 3 secondes

        async for chunk in audio_chunks:
            chunk_f32 = chunk.astype(np.float32)
            if chunk_f32.max() > 1.0:
                chunk_f32 = chunk_f32 / 32768.0

            buffer = np.concatenate([buffer, chunk_f32])

            # Transcrit dès qu'on a assez de données
            if len(buffer) >= window_size:
                segments, _ = self.model.transcribe(
                    buffer,
                    language=self.language,
                    vad_filter=self.vad_filter
                )
                for segment in segments:
                    text = segment.text.strip()
                    if text:
                        yield text

                # Garde un overlap de 0.5s pour ne pas couper les mots
                overlap = int(sample_rate * 0.5)
                buffer = buffer[-overlap:]
