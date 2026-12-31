"""Tests for the local Kokoro ONNX TTS backend."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest


def _model_files(tmp_path: Path) -> None:
    (tmp_path / "kokoro-v1.0.onnx").write_bytes(b"fake-model")
    (tmp_path / "voices-v1.0.bin").write_bytes(b"fake-voices")


def _install_fake_kokoro(monkeypatch, engine):
    fake_module = types.ModuleType("kokoro_onnx")
    fake_module.Kokoro = lambda *_args, **_kwargs: engine
    monkeypatch.setitem(sys.modules, "kokoro_onnx", fake_module)


def test_kokoro_onnx_registered():
    from openjarvis.core.registry import TTSRegistry
    from openjarvis.speech.kokoro_onnx_tts import KokoroONNXTTSBackend

    TTSRegistry.register_value("kokoro_onnx", KokoroONNXTTSBackend)
    assert TTSRegistry.contains("kokoro_onnx")
    assert TTSRegistry.get("kokoro_onnx") is KokoroONNXTTSBackend


def test_missing_model_files_raise_actionable_error(tmp_path):
    from openjarvis.speech.kokoro_onnx_tts import KokoroONNXTTSBackend

    backend = KokoroONNXTTSBackend(model_dir=tmp_path)

    with pytest.raises(FileNotFoundError, match="OPENJARVIS_KOKORO_ONNX_MODEL_DIR"):
        backend.synthesize("Bonjour")


def test_missing_package_makes_health_false(monkeypatch, tmp_path):
    from openjarvis.speech.kokoro_onnx_tts import KokoroONNXTTSBackend

    _model_files(tmp_path)
    monkeypatch.setitem(sys.modules, "kokoro_onnx", None)
    backend = KokoroONNXTTSBackend(model_dir=tmp_path)

    assert backend.health() is False


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_text_is_rejected(tmp_path, text):
    from openjarvis.speech.kokoro_onnx_tts import KokoroONNXTTSBackend

    backend = KokoroONNXTTSBackend(model_dir=tmp_path)

    with pytest.raises(ValueError, match="text must not be empty"):
        backend.synthesize(text)


def test_french_utf8_text_and_default_voice_are_passed_to_engine(monkeypatch, tmp_path):
    from openjarvis.speech.kokoro_onnx_tts import KokoroONNXTTSBackend

    _model_files(tmp_path)
    calls = []

    class Engine:
        def create(self, text, **kwargs):
            calls.append((text, kwargs))
            return np.array([0.0, 0.25, -0.25], dtype=np.float32), 24000

    engine = Engine()
    _install_fake_kokoro(monkeypatch, engine)
    backend = KokoroONNXTTSBackend(model_dir=tmp_path)

    result = backend.synthesize(
        "Bonjour à toi, où es-tu déjà allé ?", voice_id="ff_siwis"
    )

    assert calls == [
        (
            "Bonjour à toi, où es-tu déjà allé ?",
            {"voice": "ff_siwis", "speed": 1.0, "lang": "fr-fr"},
        )
    ]
    assert result.format == "wav"
    assert result.sample_rate == 24000
    assert result.duration_seconds == pytest.approx(3 / 24000)
    assert result.voice_id == "ff_siwis"
    assert result.metadata["backend"] == "kokoro_onnx"
    assert result.audio.startswith(b"RIFF")


def test_long_text_is_synthesized_in_chunks(monkeypatch, tmp_path):
    from openjarvis.speech.kokoro_onnx_tts import KokoroONNXTTSBackend

    _model_files(tmp_path)
    calls = []

    class Engine:
        def create(self, text, **kwargs):
            calls.append(text)
            return np.ones(10, dtype=np.float32), 24000

    _install_fake_kokoro(monkeypatch, Engine())
    backend = KokoroONNXTTSBackend(model_dir=tmp_path)
    text = ("Mot français avec accents éàç " * 200).strip()

    result = backend.synthesize(text)

    assert len(calls) > 1
    assert "".join(calls).replace(" ", "") == text.replace(" ", "")
    assert result.duration_seconds == pytest.approx((10 * len(calls)) / 24000)


@pytest.mark.parametrize("voice_id", ["", "bm_george", "unknown"])
def test_unsupported_voice_is_rejected(tmp_path, voice_id):
    from openjarvis.speech.kokoro_onnx_tts import KokoroONNXTTSBackend

    backend = KokoroONNXTTSBackend(model_dir=tmp_path)

    with pytest.raises(ValueError, match="unsupported Kokoro ONNX voice"):
        backend.synthesize("Bonjour", voice_id=voice_id)


@pytest.mark.parametrize("speed", [0, -1, float("inf"), float("nan")])
def test_invalid_speed_is_rejected(tmp_path, speed):
    from openjarvis.speech.kokoro_onnx_tts import KokoroONNXTTSBackend

    backend = KokoroONNXTTSBackend(model_dir=tmp_path)

    with pytest.raises(ValueError, match="speed must be"):
        backend.synthesize("Bonjour", speed=speed)


def test_close_releases_onnx_session(monkeypatch, tmp_path):
    from openjarvis.speech.kokoro_onnx_tts import KokoroONNXTTSBackend

    _model_files(tmp_path)
    closed = []

    class Session:
        def close(self):
            closed.append(True)

    engine = types.SimpleNamespace(sess=Session())
    engine.create = lambda *_args, **_kwargs: (
        np.zeros(1, dtype=np.float32),
        24000,
    )
    _install_fake_kokoro(monkeypatch, engine)
    backend = KokoroONNXTTSBackend(model_dir=tmp_path)

    backend.synthesize("Bonjour")
    backend.close()

    assert closed == [True]
    assert backend._engine is None
