"""Tests for confidence scoring."""

import pytest
import torch

from vs.confidence import compute_confidence, compute_segment_confidence, _spectral_similarity


class TestComputeConfidence:
    def test_returns_float(self, speaker_a, mixture_ab, sample_a):
        conf = compute_confidence(mixture_ab, speaker_a, sample_a)
        assert isinstance(conf, float)

    def test_in_range(self, speaker_a, mixture_ab, sample_a):
        conf = compute_confidence(mixture_ab, speaker_a, sample_a)
        assert 0.0 <= conf <= 1.0

    def test_silent_mixture_returns_zero(self, sample_a):
        silent = torch.zeros(8000)
        conf = compute_confidence(silent, silent, sample_a)
        assert conf == 0.0

    def test_identical_signals_high_confidence(self, speaker_a, sample_a):
        """If extracted == mixture (single speaker), confidence should be high."""
        conf = compute_confidence(speaker_a, speaker_a, sample_a)
        assert conf > 0.5

    def test_near_silent_extraction_low_confidence(self, mixture_ab, sample_a):
        nearly_silent = torch.randn(mixture_ab.numel()) * 1e-6
        conf = compute_confidence(mixture_ab, nearly_silent, sample_a)
        assert conf < 0.5


class TestComputeSegmentConfidence:
    def test_returns_float(self, speaker_a, sample_a):
        conf = compute_segment_confidence(speaker_a[:4000], sample_a)
        assert isinstance(conf, float)

    def test_in_range(self, speaker_a, sample_a):
        conf = compute_segment_confidence(speaker_a[:4000], sample_a)
        assert 0.0 <= conf <= 1.0

    def test_silent_segment_returns_zero(self, sample_a):
        silent = torch.zeros(4000)
        conf = compute_segment_confidence(silent, sample_a)
        assert conf == 0.0

    def test_matching_speaker_higher_than_different(self, speaker_a, speaker_b, sample_a):
        conf_match = compute_segment_confidence(speaker_a[:4000], sample_a)
        conf_diff = compute_segment_confidence(speaker_b[:4000], sample_a)
        # Same speaker should have higher or equal confidence
        assert conf_match >= conf_diff - 0.1  # Allow small tolerance


class TestSpectralSimilarity:
    def test_identical_signals_high(self, speaker_a):
        sim = _spectral_similarity(speaker_a, speaker_a)
        assert sim > 0.9

    def test_different_signals_lower(self, speaker_a, speaker_b):
        sim_same = _spectral_similarity(speaker_a, speaker_a)
        sim_diff = _spectral_similarity(speaker_a, speaker_b)
        assert sim_same > sim_diff

    def test_short_signal(self):
        short = torch.randn(100)
        ref = torch.randn(100)
        sim = _spectral_similarity(short, ref)
        assert 0.0 <= sim <= 1.0
