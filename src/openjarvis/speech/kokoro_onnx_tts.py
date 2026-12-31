"""Kokoro ONNX backend for OpenJarvis."""

from __future__ import annotations

import io
import threading
from pathlib import Path
from typing import List

import soundfile as sf

from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSBackend, TTSResult


MODEL_DIR = Path("/home/greg/kokoro-onnx-test")


@TTSRegistry.register("kokoro_onnx")
class KokoroONNXTTSBackend(TTSBackend):
    backend_id = "kokoro_onnx"

    def __init__(self):
        self._engine = None
        self._lock = threading.RLock()

    def _ensure_engine(self):
        with self._lock:
            if self._engine is None:
                from kokoro_onnx import Kokoro

                self._engine = Kokoro(
                    str(MODEL_DIR / "kokoro-v1.0.onnx"),
                    str(MODEL_DIR / "voices-v1.0.bin"),
                )
            return self._engine

    def synthesize(
        self,
        text: str,
        *,
        voice_id: str = "ff_siwis",
        speed: float = 1.0,
        output_format: str = "wav",
    ) -> TTSResult:
        if output_format.lower() != "wav":
            raise ValueError("Kokoro ONNX supports WAV only")

        with self._lock:
            engine = self._ensure_engine()
            audio, sample_rate = engine.create(
                text,
                voice=voice_id,
                speed=speed,
                lang="fr-fr",
            )

        buffer = io.BytesIO()
        sf.write(buffer, audio, sample_rate, format="WAV")

        return TTSResult(
            audio=buffer.getvalue(),
            format="wav",
            voice_id=voice_id,
            sample_rate=sample_rate,
            duration_seconds=len(audio) / sample_rate,
            metadata={"backend": "kokoro_onnx"},
        )

    def available_voices(self) -> List[str]:
        return ["ff_siwis"]

    def health(self) -> bool:
        try:
            self._ensure_engine()
            return True
        except Exception:
            return False
