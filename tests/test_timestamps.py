"""Tests for timestamp generation."""

import json
from pathlib import Path

import pytest
import torch

from vs.audio import MODEL_SAMPLE_RATE
from vs.timestamps import Segment, TimestampResult, detect_activity


class TestDetectActivity:
    def test_silent_audio_no_segments(self, sample_a):
        silent = torch.zeros(MODEL_SAMPLE_RATE * 2)  # 2 seconds of silence
        segments = detect_activity(silent, sample_a)
        assert len(segments) == 0

    def test_continuous_speech_one_segment(self, speaker_a, sample_a):
        segments = detect_activity(speaker_a, sample_a)
        assert len(segments) >= 1
        # Should cover most of the duration
        total_duration = sum(s.end - s.start for s in segments)
        audio_duration = speaker_a.numel() / MODEL_SAMPLE_RATE
        assert total_duration > audio_duration * 0.5

    def test_speech_with_gap(self, sample_a):
        """Audio with a silent gap should produce multiple segments."""
        sr = MODEL_SAMPLE_RATE
        # 0.5s speech, 0.5s silence, 0.5s speech
        from tests.conftest import make_speaker_signal
        speech = make_speaker_signal(300.0, duration=0.5)
        silence = torch.zeros(int(sr * 0.5))
        audio = torch.cat([speech, silence, speech])

        segments = detect_activity(audio, sample_a)
        assert len(segments) >= 2

    def test_segments_have_valid_fields(self, speaker_a, sample_a):
        segments = detect_activity(speaker_a, sample_a)
        for seg in segments:
            assert isinstance(seg, Segment)
            assert seg.start >= 0
            assert seg.end > seg.start
            assert 0.0 <= seg.confidence <= 1.0

    def test_segments_are_ordered(self, speaker_a, sample_a):
        segments = detect_activity(speaker_a, sample_a)
        for i in range(1, len(segments)):
            assert segments[i].start >= segments[i - 1].end

    def test_very_short_audio(self, sample_a):
        short = torch.randn(100)  # Very short
        segments = detect_activity(short, sample_a)
        # Should handle gracefully (may be empty)
        assert isinstance(segments, list)


class TestTimestampResult:
    def test_to_dict(self):
        result = TimestampResult(
            source="test.wav",
            sample="ref.wav",
            duration_sec=10.5,
            overall_confidence=0.85,
            segments=[
                Segment(start=0.0, end=3.2, confidence=0.9),
                Segment(start=5.0, end=8.1, confidence=0.8),
            ],
        )
        d = result.to_dict()
        assert d["source"] == "test.wav"
        assert d["sample"] == "ref.wav"
        assert d["duration_sec"] == 10.5
        assert d["overall_confidence"] == 0.85
        assert len(d["segments"]) == 2
        assert d["segments"][0]["start"] == 0.0
        assert d["segments"][0]["end"] == 3.2

    def test_save(self, tmp_path):
        result = TimestampResult(
            source="test.wav",
            sample="ref.wav",
            duration_sec=5.0,
            overall_confidence=0.75,
            segments=[Segment(start=1.0, end=2.5, confidence=0.8)],
        )
        json_path = tmp_path / "result.json"
        result.save(json_path)

        assert json_path.exists()
        with open(json_path) as f:
            data = json.load(f)
        assert data["source"] == "test.wav"
        assert len(data["segments"]) == 1

    def test_save_creates_dirs(self, tmp_path):
        result = TimestampResult(
            source="test.wav",
            sample="ref.wav",
            duration_sec=1.0,
            overall_confidence=0.5,
            segments=[],
        )
        json_path = tmp_path / "a" / "b" / "result.json"
        result.save(json_path)
        assert json_path.exists()

    def test_rounding(self):
        result = TimestampResult(
            source="test.wav",
            sample="ref.wav",
            duration_sec=10.123456789,
            overall_confidence=0.87654321,
            segments=[Segment(start=1.123456, end=2.987654, confidence=0.765432)],
        )
        d = result.to_dict()
        assert d["duration_sec"] == 10.123
        assert d["overall_confidence"] == 0.877
        assert d["segments"][0]["start"] == 1.123
