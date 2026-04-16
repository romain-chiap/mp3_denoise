# MP3 Denoiser

*Romain Chiappinelli & Claude Sonnet — April 2026*

MP3 noise removal script combining RNNoise, noisereduce, and DeepFilterNet.

## Setup

```bash
# Install system dependencies
brew install python@3.12 ffmpeg

# First run auto-creates the venv and installs all Python packages
./denoise --help
```

The `denoise` script bootstraps everything automatically on a fresh machine. No manual `pip install` needed.

For RNNoise methods (`twopass`, `rnnoise`) you also need a `.rnnn` model file (e.g. `sh.rnnn`) placed in the project directory. Models are available from the [rnnoise-models](https://github.com/GregorR/rnnoise-models) repository.

## Usage

```bash
# Default: DeepFilterNet at 90 dB attenuation
./denoise input.mp3 output.mp3

# DeepFilterNet — best quality, no noise section needed
./denoise input.mp3 output.mp3 --method deepfilter

# Specify noise section manually instead of auto-detecting
./denoise input.mp3 output.mp3 --noise-at 00:15 00:25

# RNNoise only
./denoise input.mp3 output.mp3 --method rnnoise

# noisereduce only
./denoise input.mp3 output.mp3 --method noisereduce

# Tune two-pass parameters
./denoise input.mp3 output.mp3 --mix 0.8 --strength 0.95

# Tune DeepFilterNet aggressiveness (lower = more conservative, default: 100)
./denoise input.mp3 output.mp3 --method deepfilter --atten-lim 30

# Use a different RNNoise model
./denoise input.mp3 output.mp3 --model ./bd.rnnn

# Adjust silence detection threshold (lower = stricter, default: -15 dB)
./denoise input.mp3 output.mp3 --silence-threshold -20
```

## Methods

| Method | Description | Requires |
|---|---|---|
| `twopass` | RNNoise then noisereduce | `.rnnn` model |
| `rnnoise` | AI-based, no noise section needed | `.rnnn` model |
| `noisereduce` | Spectral subtraction | Pure noise section (auto or manual) |
| `deepfilter` (default) | DeepFilterNet deep learning model, no noise section needed | — |

## Options

| Option | Default | Description |
|---|---|---|
| `--method` | `deepfilter` | Denoising method |
| `--model` | `./sh.rnnn` | Path to RNNoise model file |
| `--mix` | `0.8` | RNNoise blend (1.0 = full denoise, 0.0 = original) |
| `--strength` | `0.95` | noisereduce strength (0.0–1.0) |
| `--noise-at` | auto | Manual noise section, e.g. `01:20 01:25` |
| `--silence-threshold` | `-15` | dB threshold for auto noise detection |
| `--atten-lim` | `90` | DeepFilterNet max attenuation in dB |
