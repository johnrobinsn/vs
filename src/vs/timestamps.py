"""Speaker activity detection and JSON timestamp output."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import numpy as np

from vs.audio import MODEL_SAMPLE_RATE


@dataclass
class Segment:
    start: float
    end: float
    confidence: float


@dataclass
class TimestampResult:
    source: str
    sample: str
    duration_sec: float
    overall_confidence: float
    segments: list[Segment]

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "sample": self.sample,
            "duration_sec": round(self.duration_sec, 3),
            "overall_confidence": round(self.overall_confidence, 3),
            "segments": [
                {
                    "start": round(s.start, 3),
                    "end": round(s.end, 3),
                    "confidence": round(s.confidence, 3),
                }
                for s in self.segments
            ],
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


def detect_activity(
    extracted: torch.Tensor,
    enrollment: torch.Tensor,
    sample_rate: int = MODEL_SAMPLE_RATE,
    frame_duration_ms: int = 50,
    energy_threshold_db: float = -40.0,
    min_segment_sec: float = 0.1,
    merge_gap_sec: float = 0.15,
) -> list[Segment]:
    """Detect speech activity segments in the extracted audio.

    Uses energy-based voice activity detection on the extracted waveform.

    Args:
        extracted: Extracted speaker waveform [L].
        enrollment: Reference speaker waveform (for per-segment confidence).
        sample_rate: Sample rate of the audio.
        frame_duration_ms: Analysis frame duration in milliseconds.
        energy_threshold_db: Energy threshold in dB below peak for activity.
        min_segment_sec: Minimum segment duration in seconds.
        merge_gap_sec: Merge segments separated by less than this gap.

    Returns:
        List of speech activity segments.
    """
    from vs.confidence import compute_segment_confidence

    frame_size = int(sample_rate * frame_duration_ms / 1000)
    num_frames = extracted.numel() // frame_size

    if num_frames == 0:
        return []

    # Compute per-frame energy in dB
    frames = extracted[: num_frames * frame_size].view(num_frames, frame_size)
    frame_energy = (frames**2).mean(dim=1)
    frame_energy_db = 10 * torch.log10(frame_energy + 1e-10)

    # Absolute minimum energy: if peak energy is below -60 dB, treat as silence
    peak_db = frame_energy_db.max().item()
    if peak_db < -60.0:
        return []

    # Threshold relative to peak energy
    threshold = peak_db + energy_threshold_db

    # Find active frames
    active = frame_energy_db > threshold

    # Convert to segments
    raw_segments: list[tuple[float, float]] = []
    in_segment = False
    seg_start = 0.0

    for i in range(num_frames):
        t = i * frame_duration_ms / 1000.0
        if active[i] and not in_segment:
            seg_start = t
            in_segment = True
        elif not active[i] and in_segment:
            raw_segments.append((seg_start, t))
            in_segment = False

    if in_segment:
        raw_segments.append((seg_start, num_frames * frame_duration_ms / 1000.0))

    # Merge close segments
    merged: list[tuple[float, float]] = []
    for start, end in raw_segments:
        if merged and start - merged[-1][1] < merge_gap_sec:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    # Filter short segments and compute confidence
    segments: list[Segment] = []
    for start, end in merged:
        if end - start < min_segment_sec:
            continue
        start_sample = int(start * sample_rate)
        end_sample = int(end * sample_rate)
        seg_audio = extracted[start_sample:end_sample]

        conf = compute_segment_confidence(seg_audio, enrollment)
        segments.append(Segment(start=start, end=end, confidence=conf))

    return segments
