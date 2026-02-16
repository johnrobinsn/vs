"""Core extraction pipeline: load audio, run model, produce outputs."""

from __future__ import annotations

from pathlib import Path

import torch
from tqdm import tqdm

from vs.audio import MODEL_SAMPLE_RATE, load_audio, save_audio
from vs.confidence import compute_confidence
from vs.model import extract_speaker, load_model
from vs.timestamps import Segment, TimestampResult, detect_activity

# Chunked processing defaults
DEFAULT_CHUNK_SEC = 30.0
DEFAULT_OVERLAP_SEC = 2.0


def _resolve_device(device: str) -> str:
    """Resolve 'auto' device to actual device string."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _output_path(source: Path, output: Path | None) -> Path:
    """Determine output file path."""
    if output is not None:
        return Path(output)
    return source.parent / f"{source.stem}_extracted.wav"


def _json_path(audio_path: Path) -> Path:
    """Determine JSON sidecar path from audio output path."""
    return audio_path.with_suffix(".json")


def _crossfade(a: torch.Tensor, b: torch.Tensor, overlap_samples: int) -> torch.Tensor:
    """Crossfade two overlapping waveforms."""
    if overlap_samples <= 0:
        return torch.cat([a, b])

    fade_out = torch.linspace(1.0, 0.0, overlap_samples)
    fade_in = torch.linspace(0.0, 1.0, overlap_samples)

    a_tail = a[-overlap_samples:]
    b_head = b[:overlap_samples]

    crossfaded = a_tail * fade_out + b_head * fade_in

    return torch.cat([a[:-overlap_samples], crossfaded, b[overlap_samples:]])


def extract_file(
    source: str | Path,
    sample: str | Path,
    output: str | Path | None = None,
    device: str = "auto",
    quiet: bool = False,
    generate_timestamps: bool = True,
    weights_path: str | Path | None = None,
    model=None,
) -> tuple[Path, Path | None]:
    """Run the full extraction pipeline on a single file.

    Args:
        source: Path to the source audio file.
        sample: Path to the speaker sample audio file.
        output: Output file path (default: derived from source).
        device: Device string ("auto", "cpu", "cuda", etc.).
        quiet: Suppress progress output.
        generate_timestamps: Whether to generate JSON sidecar.
        weights_path: Path to model weights (None to auto-download).
        model: Pre-loaded model (to avoid reloading for batch processing).

    Returns:
        Tuple of (audio_output_path, json_output_path_or_none).
    """
    source = Path(source)
    sample_path = Path(sample)
    device = _resolve_device(device)

    # Load audio
    if not quiet:
        tqdm.write(f"Loading audio: {source.name}")
    mixture = load_audio(source)
    enrollment = load_audio(sample_path)

    # Load model if not provided
    if model is None:
        if not quiet:
            tqdm.write("Loading model...")
        model = load_model(device=device, weights_path=weights_path)

    # Determine if chunked processing is needed
    chunk_samples = int(DEFAULT_CHUNK_SEC * MODEL_SAMPLE_RATE)
    overlap_samples = int(DEFAULT_OVERLAP_SEC * MODEL_SAMPLE_RATE)

    total_samples = mixture.numel()

    if total_samples <= chunk_samples:
        # Process in one shot
        if not quiet:
            tqdm.write("Extracting target speaker...")
        extracted = extract_speaker(model, mixture, enrollment, device=device)
    else:
        # Chunked processing
        num_chunks = _count_chunks(total_samples, chunk_samples, overlap_samples)
        if not quiet:
            tqdm.write(f"Processing in {num_chunks} chunks...")

        extracted = _process_chunked(
            model, mixture, enrollment, device,
            chunk_samples, overlap_samples, quiet,
        )

    # Trim or pad to match original length
    if extracted.numel() > total_samples:
        extracted = extracted[:total_samples]
    elif extracted.numel() < total_samples:
        extracted = torch.nn.functional.pad(extracted, (0, total_samples - extracted.numel()))

    # Save audio output
    out_path = _output_path(source, output)
    save_audio(extracted, out_path)
    if not quiet:
        tqdm.write(f"Saved: {out_path}")

    # Generate timestamps and confidence
    json_out = None
    if generate_timestamps:
        overall_conf = compute_confidence(mixture, extracted, enrollment)
        segments = detect_activity(extracted, enrollment)

        result = TimestampResult(
            source=source.name,
            sample=sample_path.name,
            duration_sec=total_samples / MODEL_SAMPLE_RATE,
            overall_confidence=overall_conf,
            segments=segments,
        )

        json_out = _json_path(out_path)
        result.save(json_out)
        if not quiet:
            tqdm.write(f"Timestamps: {json_out}")
            tqdm.write(f"Confidence: {overall_conf:.2f}")

    return out_path, json_out


def _count_chunks(total: int, chunk_size: int, overlap: int) -> int:
    stride = chunk_size - overlap
    return max(1, (total - overlap + stride - 1) // stride)


def _process_chunked(
    model,
    mixture: torch.Tensor,
    enrollment: torch.Tensor,
    device: str,
    chunk_samples: int,
    overlap_samples: int,
    quiet: bool,
) -> torch.Tensor:
    """Process a long audio file in overlapping chunks with crossfade."""
    stride = chunk_samples - overlap_samples
    total = mixture.numel()
    num_chunks = _count_chunks(total, chunk_samples, overlap_samples)

    chunks: list[torch.Tensor] = []
    positions = range(0, total, stride)

    progress = tqdm(
        positions,
        desc="Chunks",
        total=num_chunks,
        disable=quiet,
    )

    for start in progress:
        end = min(start + chunk_samples, total)
        chunk = mixture[start:end]

        extracted_chunk = extract_speaker(model, chunk, enrollment, device=device)
        chunks.append(extracted_chunk)

        if len(chunks) >= num_chunks:
            break

    # Combine chunks with crossfade
    if len(chunks) == 1:
        return chunks[0]

    result = chunks[0]
    for i in range(1, len(chunks)):
        result = _crossfade(result, chunks[i], overlap_samples)

    return result
