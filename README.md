# vs — Voice Separate

Isolate a target speaker from multi-speaker audio using a short reference sample of their voice.

Built on [USEF-TSE](https://github.com/ZBang/USEF-TSE) (23.3 dB SI-SDRi on WSJ0-2mix), a state-of-the-art target speaker extraction model. Model weights auto-download from HuggingFace on first run (~188MB).

## Install

```bash
uv sync
```

## Usage

### Extract a single speaker

```bash
vs extract interview.mp3 speaker_sample.wav
```

This produces:
- `interview_extracted.wav` — full-length audio with only the target speaker (8kHz mono WAV)
- `interview_extracted.json` — speaker activity timestamps with confidence scores

### Options

```bash
vs extract source.wav ref.wav -o output.wav    # custom output path
vs extract source.wav ref.wav -d cuda           # force GPU
vs extract source.wav ref.wav -d cpu            # force CPU
vs extract source.wav ref.wav -q                # quiet mode (no progress bar)
vs extract source.wav ref.wav --no-timestamps   # skip JSON sidecar
```

### Batch processing

Process multiple files against the same speaker sample:

```bash
vs batch ./recordings/ speaker_sample.wav -o ./output/
vs batch "*.mp3" speaker_sample.wav -o ./output/
```

## JSON output

```json
{
  "source": "interview.mp3",
  "sample": "speaker_ref.wav",
  "duration_sec": 342.5,
  "overall_confidence": 0.87,
  "segments": [
    {"start": 0.0, "end": 3.2, "confidence": 0.92},
    {"start": 5.1, "end": 12.8, "confidence": 0.89}
  ]
}
```

Confidence interpretation:
- **> 0.8** — high confidence, target speaker clearly isolated
- **0.5–0.8** — moderate, target likely present but extraction may be noisy
- **< 0.5** — low, target speaker may not be in the source audio

## Development

```bash
# run tests
uv run pytest

# with coverage
uv run pytest --cov=vs --cov-report=term-missing --cov-branch

# run slow tests (real model, optional GPU)
uv run pytest --run-slow
```

## License

USEF-TSE model weights are licensed CC BY-NC 4.0 (non-commercial use only).
