# MP3 Denoiser

*Romain Chiappinelli & Claude Sonnet — April 2026*

MP3 noise removal using [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet).

## Setup

```bash
# Install system dependencies
brew install python@3.12 ffmpeg

# First run auto-creates the venv and installs all Python packages
./denoise --help
```

The `denoise` script bootstraps everything automatically on a fresh machine. No manual `pip install` needed.

## Usage

```bash
# Default: 90 dB attenuation
./denoise input.mp3 output.mp3

# Less aggressive (fewer speech artefacts)
./denoise input.mp3 output.mp3 --atten-lim 70
```

## Options

| Option | Default | Description |
|---|---|---|
| `--atten-lim` | `90` | Max attenuation in dB (lower = more conservative) |
