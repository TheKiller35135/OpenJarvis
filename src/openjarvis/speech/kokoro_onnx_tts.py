"""Local Kokoro ONNX text-to-speech backend."""

from __future__ import annotations

import io
import logging
import math
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from openjarvis.core.paths import get_data_dir
from openjarvis.core.registry import TTSRegistry
from openjarvis.speech.tts import TTSBackend, TTSResult

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_DIR = get_data_dir() / "models" / "kokoro-onnx"
_MODEL_FILENAME = "kokoro-v1.0.onnx"
_VOICES_FILENAME = "voices-v1.0.bin"
_DEFAULT_VOICE_ID = "ff_siwis"
_MAX_CHUNK_CHARS = 4_000


def _chunk_text(text: str, max_chars: int = _MAX_CHUNK_CHARS) -> Iterator[str]:
    """Yield UTF-8 text chunks without splitting ordinary words."""
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1")

    remaining = text
    while remaining:
        if len(remaining) <= max_chars:
            yield remaining
            return

        boundary = remaining.rfind(" ", 0, max_chars + 1)
        if boundary <= 0:
            boundary = max_chars
        chunk = remaining[:boundary].strip()
        if chunk:
            yield chunk
        remaining = remaining[boundary:].strip()


@TTSRegistry.register("kokoro_onnx")
class KokoroONNXTTSBackend(TTSBackend):
    """Synthesize French speech with the local Kokoro ONNX runtime.

    Model files are resolved from ``OPENJARVIS_KOKORO_ONNX_MODEL_DIR`` when
    set, otherwise from OpenJarvis's user data directory. Override
    ``model_dir`` for tests or custom installations.
    """

    backend_id = "kokoro_onnx"

    def __init__(
        self,
        *,
        model_dir: str | os.PathLike[str] | None = None,
        model_filename: str = _MODEL_FILENAME,
        voices_filename: str = _VOICES_FILENAME,
    ) -> None:
        configured_dir = os.environ.get("OPENJARVIS_KOKORO_ONNX_MODEL_DIR")
        selected_dir = model_dir or configured_dir or _DEFAULT_MODEL_DIR
        self.model_dir = Path(selected_dir).expanduser()
        self.model_path = self.model_dir / model_filename
        self.voices_path = self.model_dir / voices_filename
        self._engine: Any | None = None
        self._lock = threading.RLock()

    def _ensure_engine(self) -> Any:
        with self._lock:
            if self._engine is None:
                missing = [
                    str(path)
                    for path in (self.model_path, self.voices_path)
                    if not path.is_file()
                ]
                if missing:
                    raise FileNotFoundError(
                        "Kokoro ONNX model files are missing: "
                        + ", ".join(missing)
                        + ". Set OPENJARVIS_KOKORO_ONNX_MODEL_DIR or pass model_dir."
                    )
                try:
                    from kokoro_onnx import Kokoro
                except ImportError as exc:
                    raise RuntimeError(
                        "kokoro-onnx is not installed. Install it with "
                        "'pip install kokoro-onnx'."
                    ) from exc
                try:
                    self._engine = Kokoro(
                        str(self.model_path),
                        str(self.voices_path),
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Failed to initialize Kokoro ONNX from {self.model_dir}"
                    ) from exc
            return self._engine

    def close(self) -> None:
        """Release the ONNX session and cached engine resources."""
        with self._lock:
            engine = self._engine
            self._engine = None
            if engine is not None:
                session = getattr(engine, "sess", None)
                close = getattr(session, "close", None)
                if callable(close):
                    close()

    def synthesize(
        self,
        text: str,
        *,
        voice_id: str = "ff_siwis",
        speed: float = 1.0,
        output_format: str = "wav",
    ) -> TTSResult:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        normalized_text = text.strip()
        if not normalized_text:
            raise ValueError("text must not be empty")
        if not isinstance(voice_id, str) or voice_id not in self.available_voices():
            raise ValueError(
                f"unsupported Kokoro ONNX voice {voice_id!r}; "
                f"available voices: {', '.join(self.available_voices())}"
            )
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("speed must be a finite number greater than zero")
        if not isinstance(output_format, str) or output_format.lower() != "wav":
            raise ValueError("Kokoro ONNX supports WAV only")

        with self._lock:
            engine = self._ensure_engine()
            audio_chunks = []
            sample_rate = 0
            for chunk in _chunk_text(normalized_text):
                audio, chunk_sample_rate = engine.create(
                    chunk,
                    voice=voice_id,
                    speed=speed,
                    lang="fr-fr",
                )
                if chunk_sample_rate <= 0:
                    raise ValueError("Kokoro ONNX returned an invalid sample rate")
                if sample_rate and chunk_sample_rate != sample_rate:
                    raise ValueError("Kokoro ONNX returned inconsistent sample rates")
                sample_rate = chunk_sample_rate
                audio_chunks.append(audio)

            if not audio_chunks:
                raise ValueError("Kokoro ONNX produced no audio")
            if len(audio_chunks) == 1:
                audio = audio_chunks[0]
            else:
                import numpy as np

                audio = np.concatenate(audio_chunks)

            if len(audio) == 0:
                raise ValueError("Kokoro ONNX produced empty audio")

            import soundfile as sf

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

    def available_voices(self) -> list[str]:
        """Return voices available in the bundled French model."""
        return [_DEFAULT_VOICE_ID]

    def health(self) -> bool:
        try:
            self._ensure_engine()
            return True
        except (FileNotFoundError, ImportError, OSError, RuntimeError):
            return False

    def __enter__(self) -> KokoroONNXTTSBackend:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()
