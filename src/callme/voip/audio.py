"""Conversions audio entre le format Twilio (mu-law 8 kHz) et le pipeline
(float32 16 kHz), plus une mesure d'énergie (RMS) pour la détection de parole.

``audioop`` fait partie de la stdlib jusqu'à Python 3.12 ; sur 3.13+ il faut
le paquet ``audioop-lts``. L'import ci-dessous gère les deux cas.
"""

from __future__ import annotations

import base64

import numpy as np

try:  # Python <= 3.12
    import audioop
except ImportError:  # Python >= 3.13
    import audioop_lts as audioop  # type: ignore[no-redef]

_TWILIO_RATE = 8000
_PIPELINE_RATE = 16000
_SAMPLE_WIDTH = 2  # 16-bit PCM


def rms(samples: np.ndarray) -> float:
    """Énergie RMS d'un buffer audio float32 (0.0 si vide)."""
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def mulaw8k_to_float16k(payload_b64: str) -> np.ndarray:
    """Décode un payload Twilio (mu-law 8 kHz, base64) en float32 16 kHz."""
    mulaw = base64.b64decode(payload_b64)
    pcm16_8k = audioop.ulaw2lin(mulaw, _SAMPLE_WIDTH)
    pcm16_16k, _ = audioop.ratecv(
        pcm16_8k, _SAMPLE_WIDTH, 1, _TWILIO_RATE, _PIPELINE_RATE, None
    )
    samples = np.frombuffer(pcm16_16k, dtype=np.int16)
    return samples.astype(np.float32) / 32768.0


def float16k_to_mulaw8k(audio: np.ndarray) -> str:
    """Encode un buffer float32 16 kHz en payload Twilio (mu-law 8 kHz, base64)."""
    pcm16_16k = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
    pcm16_8k, _ = audioop.ratecv(
        pcm16_16k, _SAMPLE_WIDTH, 1, _PIPELINE_RATE, _TWILIO_RATE, None
    )
    mulaw = audioop.lin2ulaw(pcm16_8k, _SAMPLE_WIDTH)
    return base64.b64encode(mulaw).decode("ascii")
