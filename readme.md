# MP3 Denoiser

*Romain Chiappinelli & Claude Sonnet — April 2026*

Simple MP3 noise removal script combining RNNoise (AI) and noisereduce (spectral subtraction).

## Setup

```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install soundfile numpy scipy noisereduce

# Install ffmpeg
brew install ffmpeg
```

You also need a `.rnnn` RNNoise model file (e.g. `sh.rnnn` or `bd.rnnn`) placed in the same directory. Models are available from the [rnnoise-models](https://github.com/GregorR/rnnoise-models) repository.

## Usage

```bash
# Default: two-pass (RNNoise mix 0.8, then noisereduce strength 0.95) with auto noise detection
python denoise_audio.py input.mp3 output.mp3

# Specify noise section manually instead of auto-detecting
python denoise_audio.py input.mp3 output.mp3 --noise-at 00:15 00:25

# RNNoise only
python denoise_audio.py input.mp3 output.mp3 --method rnnoise

# noisereduce only
python denoise_audio.py input.mp3 output.mp3 --method noisereduce

# Tune the two-pass parameters
python denoise_audio.py input.mp3 output.mp3 --mix 0.8 --strength 0.95

# Use a different RNNoise model
python denoise_audio.py input.mp3 output.mp3 --model ./bd.rnnn

# Adjust silence detection threshold (lower = stricter, default: -15 dB)
python denoise_audio.py input.mp3 output.mp3 --silence-threshold -20
```

## Methods

| Method | Description | Requires |
|---|---|---|
| `twopass` (default) | RNNoise then noisereduce | `.rnnn` model |
| `rnnoise` | AI-based, no noise section needed | `.rnnn` model |
| `noisereduce` | Spectral subtraction | Pure noise section (auto or manual) |

## Options

| Option | Default | Description |
|---|---|---|
| `--method` | `twopass` | Denoising method |
| `--model` | `./sh.rnnn` | Path to RNNoise model file |
| `--mix` | `0.8` | RNNoise blend (1.0 = full denoise, 0.0 = original) |
| `--strength` | `0.95` | noisereduce strength (0.0–1.0) |
| `--noise-at` | auto | Manual noise section, e.g. `01:20 01:25` |
| `--silence-threshold` | `-15` | dB threshold for auto noise detection |
