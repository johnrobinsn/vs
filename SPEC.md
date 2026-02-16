# vs — Voice Separate

## Overview

`vs` is a command-line tool that isolates a target speaker from a multi-speaker audio file, given a short reference sample of that speaker's voice. It produces a full-length output audio file with only the target speaker's voice preserved (silence replaces all other speakers).

## Core Model: USEF-TSE

**USEF-TSE** (Universal Speaker Embedding Free Target Speaker Extraction) is the selected approach.

- **Paper:** arXiv:2409.02615 (Sep 2024, published IEEE/ACM TASLP 2025)
- **Code:** https://github.com/ZBang/USEF-TSE
- **Pretrained weights:** https://huggingface.co/ZBang/USEF-TSE
- **License:** CC BY-NC 4.0 (non-commercial — acceptable for this project's personal use)
- **Performance:** 23.3 dB SI-SDRi on WSJ0-2mix (second only to LExt which has no public code)
- **Architecture:** Uses multi-head cross-attention as a frame-level target speaker feature extractor, attending directly to the enrollment audio — no separate speaker embedding model required

### Why USEF-TSE

- Pretrained weights available on HuggingFace (no training needed)
- No separate speaker embedding model required (simpler pipeline)
- Near-SOTA quality (23.3 dB SI-SDRi)
- Runs faster than realtime on consumer NVIDIA GPUs
- Works with short enrollment samples (< 1 minute)
- Handles variable number of speakers

## CLI Interface

### Command Name

`vs`

### Argument Parser

Click (decorator-based, good subcommand support)

### Subcommands

#### `vs extract` — Primary command

Extracts the target speaker from a source audio file.

```
vs extract SOURCE SAMPLE [OPTIONS]

Arguments:
  SOURCE    Path to the source audio file (MP3 or WAV)
  SAMPLE    Path to the speaker sample audio file (MP3 or WAV)

Options:
  -o, --output PATH       Output file path (default: SOURCE_extracted.wav)
  -d, --device TEXT        Device to use: "auto", "cpu", "cuda", "cuda:0", etc. (default: auto)
  -q, --quiet              Suppress progress bar and non-essential output
  --no-timestamps          Skip generating speaker activity timestamps JSON
```

**Output:** 16kHz WAV file with the target speaker isolated. By default, a JSON sidecar file with speaker activity timestamps is also generated.

#### `vs batch` — Batch processing

Processes multiple source files against the same speaker sample.

```
vs batch SOURCES SAMPLE [OPTIONS]

Arguments:
  SOURCES   Directory or glob pattern of source audio files
  SAMPLE    Path to the speaker sample audio file (MP3 or WAV)

Options:
  -o, --output-dir PATH   Output directory (default: ./output/)
  -d, --device TEXT        Device to use (default: auto)
  -q, --quiet              Suppress progress bar and non-essential output
  --no-timestamps          Skip generating speaker activity timestamps JSON
```

**Output:** One WAV file per source file in the output directory, plus JSON sidecars.

### Device Selection

- **Auto-detect (default):** Use CUDA if available, fall back to CPU
- **Override via `--device`:** Explicitly choose `cpu`, `cuda`, or specific GPU like `cuda:1`

### Progress

- Show progress bar with ETA by default (using `tqdm` or `click.progressbar`)
- Suppress with `--quiet` flag
- For batch mode, show per-file progress and overall batch progress

## Input/Output Specifications

### Input

- **Source audio:** MP3 or WAV, any sample rate, any duration, mono or stereo
- **Speaker sample:** MP3 or WAV, any sample rate, < 1 minute recommended (but no hard limit), mono or stereo
- Internal processing at 8kHz mono (resample on load; USEF-TSE operates at 8kHz)

### Output

#### Audio File

- Format: 8kHz mono WAV
- Full duration matching the source file
- Target speaker's voice preserved; all other speakers replaced with silence
- Default filename: `{source_stem}_extracted.wav` in the same directory as source

#### Speaker Activity Timestamps (JSON sidecar)

Generated alongside the audio output by default (suppress with `--no-timestamps`).

```json
{
  "source": "interview.mp3",
  "sample": "speaker_ref.wav",
  "duration_sec": 342.5,
  "overall_confidence": 0.87,
  "segments": [
    {"start": 0.0, "end": 3.2, "confidence": 0.92},
    {"start": 5.1, "end": 12.8, "confidence": 0.89},
    {"start": 15.3, "end": 18.7, "confidence": 0.74}
  ]
}
```

- `overall_confidence`: Aggregate confidence that the target speaker was found and successfully extracted (0.0–1.0)
- `segments[].confidence`: Per-segment extraction confidence
- Filename: `{source_stem}_extracted.json`

### Confidence Scoring

The tool always produces output, even when the target speaker may not be present. The `overall_confidence` score in the JSON sidecar indicates extraction quality:

- **> 0.8:** High confidence, target speaker clearly isolated
- **0.5–0.8:** Moderate confidence, target speaker likely present but extraction may be noisy
- **< 0.5:** Low confidence, target speaker may not be in the source audio

The confidence is derived from the energy ratio of the extracted signal vs. the original mixture, combined with similarity between the extracted audio's speaker characteristics and the reference sample.

## Model Management

- Weights are auto-downloaded from HuggingFace on first run
- Cached in the standard HuggingFace cache directory (`~/.cache/huggingface/`)
- No separate download command needed
- Print a message during download: "Downloading USEF-TSE model weights (first run only)..."

## Project Structure

```
vs/
├── pyproject.toml          # Project config, dependencies, entry point
├── SPEC.md                 # This specification
├── src/
│   └── vs/
│       ├── __init__.py
│       ├── cli.py           # Click CLI entry point with subcommands
│       ├── extract.py       # Core extraction logic
│       ├── audio.py         # Audio I/O: load, resample, save
│       ├── model.py         # Model loading, inference wrapper around USEF-TSE
│       ├── timestamps.py    # Speaker activity detection and JSON output
│       └── confidence.py    # Confidence scoring logic
├── tests/
│   ├── conftest.py          # Shared fixtures (synthetic audio generation)
│   ├── test_cli.py          # CLI integration tests
│   ├── test_extract.py      # Extraction pipeline tests
│   ├── test_audio.py        # Audio I/O tests
│   ├── test_model.py        # Model loading/inference tests
│   ├── test_timestamps.py   # Timestamp generation tests
│   └── test_confidence.py   # Confidence scoring tests
└── .coveragerc              # Coverage configuration
```

## Tech Stack

- **Language:** Python 3.10+
- **Package manager:** uv
- **CLI framework:** Click
- **ML framework:** PyTorch
- **Audio I/O:** torchaudio (loading, resampling, saving)
- **Model:** USEF-TSE (via HuggingFace weights)
- **Progress bar:** tqdm
- **Testing:** pytest + pytest-cov
- **Coverage:** pytest-cov with coverage.py

## Dependencies

### Runtime

- `click` — CLI framework
- `torch` — PyTorch for model inference
- `torchaudio` — Audio I/O and resampling
- `huggingface-hub` — Model weight download and caching
- `tqdm` — Progress bars
- `numpy` — Array operations

### Development

- `pytest` — Test framework
- `pytest-cov` — Coverage integration
- `ruff` — Linting and formatting

## Testing Strategy

### Principles

- All tests must be runnable from the CLI via `uv run pytest`
- No manual testing required — full automation
- Tests should not require GPU (use CPU with small synthetic data)
- Tests should not require network access after initial model download (mock model for unit tests)

### Synthetic Test Data Generation

Tests generate their own audio fixtures programmatically — no shipped test audio files.

**Approach:**
1. Generate distinct synthetic "speakers" using different sine wave frequencies/patterns or simple speech-like signals
2. Mix them together at known ratios to create test mixtures
3. Use the known clean sources as ground truth for extraction quality measurement

**Fixture functions (in `conftest.py`):**
- `make_speaker_signal(freq, duration, sample_rate)` — Generate a synthetic speaker signal
- `make_mixture(signals, gains)` — Mix multiple signals together
- `make_test_pair()` — Return a (mixture, sample, expected_output) tuple

### Test Levels

#### Unit Tests

- **`test_audio.py`**: Audio loading (MP3, WAV), resampling to 16kHz, mono conversion, saving WAV output
- **`test_model.py`**: Model download/caching, model loading, inference on synthetic data (mock model for speed)
- **`test_timestamps.py`**: Timestamp detection from extracted audio, JSON serialization, edge cases (no speech, continuous speech)
- **`test_confidence.py`**: Confidence calculation, edge cases (silent output, identical input/output)

#### Integration Tests

- **`test_extract.py`**: Full extraction pipeline with mocked model, verify output shape/format, verify JSON sidecar generation
- **`test_cli.py`**: CLI invocation via `click.testing.CliRunner`, argument parsing, error handling, exit codes, batch mode with temp directories

#### Quality Tests (slower, marked with `@pytest.mark.slow`)

- End-to-end extraction with real USEF-TSE model on synthetic data
- Verify output audio has expected properties (target signal energy preserved, non-target suppressed)
- Measure SI-SDR improvement on synthetic mixtures

### Coverage

- **Tool:** pytest-cov with coverage.py
- **Target:** 90%+ line coverage, 80%+ branch coverage
- **Configuration:** `.coveragerc` for source paths and exclusions
- **CI integration:** `uv run pytest --cov=vs --cov-report=term-missing --cov-branch`
- **Excluded from coverage:** Model download code (network-dependent), `__main__.py` entry point

### Running Tests

```bash
# All tests (excluding slow)
uv run pytest

# All tests including slow (requires GPU + model download)
uv run pytest --run-slow

# With coverage
uv run pytest --cov=vs --cov-report=term-missing --cov-branch

# Specific test file
uv run pytest tests/test_cli.py -v
```

## Error Handling

| Scenario | Behavior |
|----------|----------|
| Source file not found | Exit code 1, clear error message |
| Sample file not found | Exit code 1, clear error message |
| Unsupported audio format | Exit code 1, message listing supported formats |
| Model download fails | Exit code 1, message with manual download instructions |
| GPU out of memory | Fall back to CPU with warning, or exit if CPU also fails |
| Corrupted audio file | Exit code 1, message identifying which file is corrupted |
| Output directory doesn't exist | Create it automatically |
| Target speaker not detected | Still produce output, low confidence score in JSON |

## Performance Requirements

- **Faster than realtime:** Processing time < audio duration on consumer NVIDIA GPU (RTX 3060+)
- **CPU fallback:** Should complete processing (may be slower than realtime on CPU)
- **Memory:** Should handle arbitrarily long files via chunked processing if needed
- **Startup:** Model loading should be < 5 seconds (after initial download)

## Chunked Processing for Long Files

For files that exceed GPU memory when processed as a single tensor:

1. Split source audio into overlapping chunks (e.g., 30-second chunks with 2-second overlap)
2. Process each chunk independently with the same speaker sample
3. Cross-fade overlapping regions to avoid artifacts at chunk boundaries
4. Concatenate results into final output

The chunk size should be configurable internally but not exposed as a CLI flag (auto-tuned based on available memory).
