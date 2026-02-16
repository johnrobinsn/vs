"""Tests for audio I/O module."""

from pathlib import Path

import pytest
import soundfile as sf
import torch

from vs.audio import MODEL_SAMPLE_RATE, load_audio, save_audio


class TestLoadAudio:
    def test_load_wav(self, tmp_wav):
        audio = load_audio(tmp_wav)
        assert isinstance(audio, torch.Tensor)
        assert audio.dim() == 1
        assert audio.numel() > 0

    def test_load_wav_correct_sample_rate(self, tmp_wav):
        audio = load_audio(tmp_wav)
        expected_samples = int(1.0 * MODEL_SAMPLE_RATE)
        assert abs(audio.numel() - expected_samples) <= 1

    def test_load_stereo_to_mono(self, tmp_wav_stereo):
        audio = load_audio(tmp_wav_stereo)
        assert audio.dim() == 1

    def test_load_resamples(self, tmp_path):
        """Loading audio at a different sample rate should resample."""
        wav_path = tmp_path / "highsr.wav"
        sr_original = 16000
        data = torch.randn(sr_original).numpy()  # 1 second at 16kHz
        sf.write(str(wav_path), data, sr_original)

        audio = load_audio(wav_path, target_sr=MODEL_SAMPLE_RATE)
        expected_samples = int(1.0 * MODEL_SAMPLE_RATE)
        assert abs(audio.numel() - expected_samples) <= 10

    def test_load_nonexistent_raises(self):
        with pytest.raises(FileNotFoundError):
            load_audio("/nonexistent/file.wav")

    def test_load_unsupported_format_raises(self, tmp_path):
        bad_file = tmp_path / "test.txt"
        bad_file.write_text("not audio")
        with pytest.raises(ValueError, match="Unsupported audio format"):
            load_audio(bad_file)


class TestSaveAudio:
    def test_save_1d(self, tmp_path):
        out_path = tmp_path / "out.wav"
        signal = torch.randn(8000)
        save_audio(signal, out_path)
        assert out_path.exists()

        data, sr = sf.read(str(out_path))
        assert sr == MODEL_SAMPLE_RATE
        assert data.ndim == 1

    def test_save_2d(self, tmp_path):
        out_path = tmp_path / "out.wav"
        signal = torch.randn(1, 8000)
        save_audio(signal, out_path)
        assert out_path.exists()

    def test_save_creates_dirs(self, tmp_path):
        out_path = tmp_path / "a" / "b" / "c" / "out.wav"
        signal = torch.randn(8000)
        save_audio(signal, out_path)
        assert out_path.exists()

    def test_save_and_reload_preserves_data(self, tmp_path):
        out_path = tmp_path / "roundtrip.wav"
        # Use bounded signal (within [-1, 1]) to avoid 16-bit WAV clipping
        original = torch.sin(torch.linspace(0, 20 * torch.pi, 4000)) * 0.8
        save_audio(original, out_path)

        loaded = load_audio(out_path)
        # WAV 16-bit PCM encoding introduces quantization noise
        assert torch.allclose(original, loaded, atol=1e-3)
