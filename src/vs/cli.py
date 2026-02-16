"""Click CLI entry point with extract and batch subcommands."""

from __future__ import annotations

import glob as globmod
import sys
from pathlib import Path

import click

from vs.audio import SUPPORTED_EXTENSIONS


@click.group()
@click.version_option(package_name="vs")
def main():
    """vs — Voice Separate: isolate a target speaker from multi-speaker audio."""
    pass


@main.command()
@click.argument("source", type=click.Path(exists=True, dir_okay=False))
@click.argument("sample", type=click.Path(exists=True, dir_okay=False))
@click.option("-o", "--output", type=click.Path(), default=None, help="Output file path.")
@click.option(
    "-d", "--device", default="auto",
    help='Device to use: "auto", "cpu", "cuda", "cuda:0", etc.',
)
@click.option("-q", "--quiet", is_flag=True, help="Suppress progress bar and non-essential output.")
@click.option("--no-timestamps", is_flag=True, help="Skip generating speaker activity timestamps JSON.")
def extract(source, sample, output, device, quiet, no_timestamps):
    """Extract a target speaker from a source audio file.

    SOURCE is the path to the multi-speaker audio file (MP3 or WAV).
    SAMPLE is the path to a reference sample of the target speaker's voice.
    """
    from vs.extract import extract_file

    try:
        audio_out, json_out = extract_file(
            source=source,
            sample=sample,
            output=output,
            device=device,
            quiet=quiet,
            generate_timestamps=not no_timestamps,
        )
    except (FileNotFoundError, ValueError) as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except RuntimeError as e:
        if "CUDA out of memory" in str(e):
            click.echo("GPU out of memory. Retrying on CPU...", err=True)
            try:
                audio_out, json_out = extract_file(
                    source=source,
                    sample=sample,
                    output=output,
                    device="cpu",
                    quiet=quiet,
                    generate_timestamps=not no_timestamps,
                )
            except Exception as e2:
                click.echo(f"Error: {e2}", err=True)
                sys.exit(1)
        else:
            click.echo(f"Error: {e}", err=True)
            sys.exit(1)


@main.command()
@click.argument("sources", type=str)
@click.argument("sample", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "-o", "--output-dir", type=click.Path(), default="./output/",
    help="Output directory.",
)
@click.option(
    "-d", "--device", default="auto",
    help='Device to use: "auto", "cpu", "cuda", "cuda:0", etc.',
)
@click.option("-q", "--quiet", is_flag=True, help="Suppress progress bar and non-essential output.")
@click.option("--no-timestamps", is_flag=True, help="Skip generating speaker activity timestamps JSON.")
def batch(sources, sample, output_dir, device, quiet, no_timestamps):
    """Process multiple source files against the same speaker sample.

    SOURCES is a directory or glob pattern of source audio files.
    SAMPLE is the path to a reference sample of the target speaker's voice.
    """
    from vs.extract import extract_file
    from vs.model import load_model

    # Resolve source files
    sources_path = Path(sources)
    if sources_path.is_dir():
        files = sorted(
            p for p in sources_path.iterdir()
            if p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    else:
        files = sorted(Path(p) for p in globmod.glob(sources))
        files = [f for f in files if f.suffix.lower() in SUPPORTED_EXTENSIONS]

    if not files:
        click.echo(f"Error: No audio files found matching '{sources}'", err=True)
        sys.exit(1)

    if not quiet:
        click.echo(f"Found {len(files)} audio file(s) to process")

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    # Resolve device and load model once
    device_str = device
    if device_str == "auto":
        import torch
        device_str = "cuda" if torch.cuda.is_available() else "cpu"

    if not quiet:
        click.echo("Loading model...")

    try:
        model = load_model(device=device_str)
    except Exception as e:
        click.echo(f"Error loading model: {e}", err=True)
        sys.exit(1)

    # Process each file
    for i, source_file in enumerate(files, 1):
        if not quiet:
            click.echo(f"\n[{i}/{len(files)}] Processing: {source_file.name}")

        out_path = output_dir_path / f"{source_file.stem}_extracted.wav"

        try:
            extract_file(
                source=source_file,
                sample=sample,
                output=out_path,
                device=device_str,
                quiet=quiet,
                generate_timestamps=not no_timestamps,
                model=model,
            )
        except Exception as e:
            click.echo(f"Error processing {source_file.name}: {e}", err=True)
            continue

    if not quiet:
        click.echo(f"\nDone. Output in: {output_dir_path}")
