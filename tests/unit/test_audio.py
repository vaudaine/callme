"""Tests des conversions audio µ-law <-> float et de la mesure RMS."""

from __future__ import annotations

import numpy as np
import pytest

audio = pytest.importorskip(
    "callme.voip.audio",
    reason="audioop indisponible (Python 3.13 sans audioop-lts)",
)


def test_rms_buffer_vide() -> None:
    assert audio.rms(np.array([], dtype=np.float32)) == 0.0


def test_rms_silence() -> None:
    assert audio.rms(np.zeros(160, dtype=np.float32)) == 0.0


def test_rms_constante() -> None:
    samples = np.full(160, 0.5, dtype=np.float32)
    assert audio.rms(samples) == pytest.approx(0.5, abs=1e-6)


def test_rms_detecte_parole_vs_silence() -> None:
    silence = np.full(320, 0.001, dtype=np.float32)
    parole = np.full(320, 0.2, dtype=np.float32)
    assert audio.rms(silence) < 0.015 < audio.rms(parole)


def test_roundtrip_mulaw_preserve_la_forme() -> None:
    t = np.linspace(0, 1, 16000, endpoint=False)
    original = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    payload = audio.float16k_to_mulaw8k(original)
    assert isinstance(payload, str) and len(payload) > 0

    decoded = audio.mulaw8k_to_float16k(payload)
    assert decoded.dtype == np.float32
    assert abs(len(decoded) - len(original)) <= 4

    n = min(len(decoded), len(original))
    corr = np.corrcoef(original[:n], decoded[:n])[0, 1]
    assert corr > 0.9


def test_payload_silence_est_decodable() -> None:
    silence = np.zeros(160, dtype=np.float32)
    payload = audio.float16k_to_mulaw8k(silence)
    decoded = audio.mulaw8k_to_float16k(payload)
    assert audio.rms(decoded) == pytest.approx(0.0, abs=1e-3)
