import numpy as np
from typing import AsyncGenerator
from .base import BaseTTS
import librosa


class F5TTS(BaseTTS):
    """
    Implémentation TTS basée sur F5-TTS avec clonage vocal.
    Installe avec : pip install f5-tts
    GitHub : https://github.com/SWivid/F5-TTS

    Permet de cloner n'importe quelle voix à partir de 10-30 secondes d'audio.
    """

    def __init__(
        self,
        reference_audio: str,
        reference_text: str,
        speed: float = 1.0,
        device: str = "cuda"
    ):
        """
        Args:
            reference_audio: chemin vers le fichier WAV de ta voix (10-30 sec)
            reference_text : transcription exacte de cet audio
            speed          : vitesse de parole (1.0 = normale)
            device         : "cuda" ou "cpu"
        """
        self.reference_audio = reference_audio
        self.reference_text = reference_text
        self.speed = speed
        self.device = device
        self.model = None

    def load(self) -> None:
        print(f"[TTS] Chargement F5-TTS sur {self.device}...")
        from f5_tts.api import F5TTS as F5TTSModel
        self.model = F5TTSModel(device=self.device)
        print("[TTS] Modèle chargé ✅")
        print(f"[TTS] Voix de référence : {self.reference_audio}")

    # def load(self) -> None:
    #     from huggingface_hub import hf_hub_download
    #     from f5_tts.api import F5TTS as F5TTSModel

    #     print("[TTS] Téléchargement du modèle français...")
    #     ckpt = hf_hub_download(
    #         repo_id="RASPIAUDIO/F5-French-MixedSpeakers-reduced",
    #         filename="model_last_reduced.pt"
    #     )
    #     vocab = hf_hub_download(
    #         repo_id="RASPIAUDIO/F5-French-MixedSpeakers-reduced",
    #         filename="vocab.txt"
    #     )
    #     print(f"[TTS] Modèle : {ckpt}")
    #     print(f"[TTS] Vocab  : {vocab}")

    #     self.model = F5TTSModel(
    #         ckpt_file=ckpt,
    #         vocab_file=vocab,
    #         device=self.device
    #     )
    #     print("[TTS] Modèle français chargé ✅")

    def unload(self) -> None:
        self.model = None
        print("[TTS] Modèle déchargé")


    async def synthesize(self, text: str) -> np.ndarray:
        audio, sample_rate, _ = self.model.infer(
            ref_file=self.reference_audio,
            ref_text=self.reference_text,
            gen_text=text,
            speed=self.speed
        )
        audio = audio.squeeze().astype(np.float32)

        # Normalise
        audio = audio / (np.max(np.abs(audio)) + 1e-8)

        # Rééchantillonne 24kHz → 16kHz
        # if sample_rate != 16000:
        print(f"[TTS] sample_rate retourné : {sample_rate}")
        print(f"[TTS] Durée avant resample : {len(audio)/sample_rate:.2f}s")
        audio = librosa.resample(audio, orig_sr=24000, target_sr=16000)
        print(f"[TTS] Durée après resample : {len(audio)/16000:.2f}s")
        print(f"[TTS] Rééchantillonné {sample_rate}Hz → 16000Hz")

        return audio

    async def synthesize_stream(
        self, text_chunks: AsyncGenerator[str, None]
    ) -> AsyncGenerator[np.ndarray, None]:
        """
        Synthèse en streaming : génère l'audio phrase par phrase.
        Dès qu'une phrase est complète (point, virgule...) on synthétise
        sans attendre la fin du texte complet.
        """
        if self.model is None:
            raise RuntimeError("Modèle non chargé.")

        buffer = ""

        async for chunk in text_chunks:
            buffer += chunk

            # Cherche une fin de phrase dans le buffer
            sentences = self._split_sentences(buffer)

            if len(sentences) > 1:
                # Synthétise toutes les phrases complètes sauf la dernière
                # (qui est peut-être incomplète)
                for sentence in sentences[:-1]:
                    if sentence:
                        audio = await self.synthesize(sentence)
                        yield audio

                # Garde le reste pour le prochain chunk
                buffer = sentences[-1]

        # Synthétise ce qui reste à la fin
        if buffer.strip():
            audio = await self.synthesize(buffer.strip())
            yield audio
