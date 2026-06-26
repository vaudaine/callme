import numpy as np
from typing import AsyncGenerator
from .base import BaseTTS


class KokoroTTS(BaseTTS):

    def __init__(self, voice: str = "ff_siwis", speed: float = 1.0, device: str = "cuda"):
        self.voice = voice
        self.speed = speed
        self.device = device
        self.pipeline = None
        self.sample_rate = 24000  # Kokoro génère à 24kHz

    def load(self) -> None:
        print(f"[TTS] Chargement Kokoro voix={self.voice}...")
        from kokoro import KPipeline
        self.pipeline = KPipeline(lang_code='fr-fr')
        print("[TTS] Kokoro chargé ✅")

    def unload(self) -> None:
        self.pipeline = None

    async def synthesize(self, text: str) -> np.ndarray:
        import librosa
        chunks = []
        for _, _, audio in self.pipeline(text, voice=self.voice, speed=self.speed):
            chunks.append(audio)
        audio = np.concatenate(chunks) if chunks else np.array([], dtype=np.float32)

        # Rééchantillonne 24kHz → 16kHz
        audio = librosa.resample(audio, orig_sr=24000, target_sr=16000)
        return audio.astype(np.float32)

    async def synthesize_stream(
        self, text_chunks: AsyncGenerator[str, None]
    ) -> AsyncGenerator[np.ndarray, None]:
        import librosa
        buffer = ""
        async for chunk in text_chunks:
            buffer += chunk
            sentences = self._split_sentences(buffer)
            if len(sentences) > 1:
                for sentence in sentences[:-1]:
                    if sentence:
                        audio = await self.synthesize(sentence)
                        yield audio
                buffer = sentences[-1]
        if buffer.strip():
            audio = await self.synthesize(buffer.strip())
            yield audio
