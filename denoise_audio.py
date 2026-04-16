#!/usr/bin/env python3
"""
MP3 noise removal script.

Methods available:
  - twopass     (default): RNNoise first, then noisereduce — best quality
  - rnnoise               : AI-based only, no noise section needed
  - noisereduce           : spectral subtraction only
  - deepfilter            : DeepFilterNet deep learning model, no noise section needed

Install dependencies:
    pip install soundfile numpy scipy noisereduce deepfilternet
    brew install ffmpeg
"""

import sys
import subprocess
import tempfile
import os
import numpy as np
import soundfile as sf


def parse_mmss(mmss: str) -> int:
    """Parse a mm:ss string and return total seconds."""
    parts = mmss.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid time format '{mmss}', expected mm:ss (e.g. 01:23)")
    minutes, seconds = int(parts[0]), int(parts[1])
    if seconds < 0 or seconds > 59:
        raise ValueError(f"Seconds must be 0–59, got {seconds}")
    return minutes * 60 + seconds


def mp3_to_wav(input_path: str, wav_path: str, sample_rate: int):
    """Decode MP3 to WAV at the given sample rate using ffmpeg."""
    subprocess.run(
        ["ffmpeg", "-y", "-i", input_path, "-ar", str(sample_rate), wav_path],
        check=True, capture_output=True
    )


def wav_to_mp3(wav_path: str, output_path: str):
    """Encode WAV to MP3 using ffmpeg."""
    subprocess.run(
        ["ffmpeg", "-y", "-i", wav_path, "-codec:a", "libmp3lame", "-q:a", "2", output_path],
        check=True, capture_output=True
    )


def denoise_rnnoise(input_path: str, output_path: str, model_path: str = "./sh.rnnn", mix: float = 0.8):
    """
    Denoise using RNNoise via ffmpeg's arnndn filter (AI-based, no noise profile needed).

    Args:
        input_path:  Path to the input MP3 file.
        output_path: Path to save the denoised MP3 file.
        model_path:  Path to the .rnnn model file (default: ./sh.rnnn).
        mix:         Blend between denoised and original (1.0 = full denoise, 0.0 = original).
    """
    if not os.path.exists(model_path):
        print(f"ERROR: RNNoise model not found at '{model_path}'.")
        print("Download a .rnnn model and place it at that path.")
        sys.exit(1)

    print(f"  Using RNNoise model: {model_path} | mix: {mix}")
    print("  Reducing noise with RNNoise...")

    subprocess.run(
        ["ffmpeg", "-y", "-i", input_path,
         "-af", f"arnndn=m={model_path}:mix={mix}",
         "-codec:a", "libmp3lame", "-q:a", "2", output_path],
        check=True, capture_output=True
    )


def detect_noise_section(input_path: str, threshold_db: float = -15.0, min_duration: float = 1.0):
    """
    Use ffmpeg silencedetect to find the longest voiceless section in the audio.

    Returns:
        (start_sec, end_sec) of the longest silent section, or (None, None) if none found.
    """
    import re

    result = subprocess.run(
        ["ffmpeg", "-i", input_path,
         "-af", f"silencedetect=noise={threshold_db}dB:d={min_duration}",
         "-f", "null", "-"],
        capture_output=True, text=True
    )

    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", result.stderr)]
    ends   = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", result.stderr)]

    segments = [
        (starts[i], ends[i], ends[i] - starts[i])
        for i in range(min(len(starts), len(ends)))
    ]

    if not segments:
        return None, None

    best = max(segments, key=lambda s: s[2])
    return best[0], best[1]


def resolve_noise_section(input_path: str, noise_at, silence_threshold: float):
    """Resolve noise section from --noise-at or auto-detection. Returns (start, end) in seconds."""
    if noise_at:
        return parse_mmss(noise_at[0]), parse_mmss(noise_at[1])

    print("  Scanning for voiceless sections...")
    noise_start, noise_end = detect_noise_section(input_path, threshold_db=silence_threshold)
    if noise_start is None:
        print(f"  ERROR: no silent section found (threshold: {silence_threshold}dB). "
              "Try lowering --silence-threshold or use --noise-at manually.")
        sys.exit(1)
    fmt = lambda s: f"{int(s) // 60:02d}:{int(s) % 60:02d}"
    print(f"  Auto-detected noise section: {fmt(noise_start)} – {fmt(noise_end)} "
          f"({noise_end - noise_start:.2f}s)")
    return noise_start, noise_end


def denoise_noisereduce(input_path: str, output_path: str,
                        noise_start_sec: float = 0, noise_end_sec: float = 1,
                        prop_decrease: float = 0.95):
    """
    Denoise using spectral subtraction (noisereduce).
    """
    import noisereduce as nr

    print(f"  Reducing noise with noisereduce (strength: {prop_decrease})...")

    with tempfile.TemporaryDirectory() as tmp:
        wav_in  = os.path.join(tmp, "input.wav")
        wav_out = os.path.join(tmp, "output.wav")

        mp3_to_wav(input_path, wav_in, sample_rate=44100)

        samples, sample_rate = sf.read(wav_in, dtype="float32")
        stereo = samples.ndim == 2
        channels = samples.shape[1] if stereo else 1

        noise_start_idx = int(sample_rate * noise_start_sec)
        noise_end_idx   = min(int(sample_rate * noise_end_sec), len(samples))

        if noise_start_idx >= len(samples):
            print(f"  ERROR: noise start time {noise_start_sec}s is beyond audio length.")
            sys.exit(1)
        if noise_start_idx >= noise_end_idx:
            print("  ERROR: noise end time must be after start time.")
            sys.exit(1)

        if stereo:
            noise_sample = samples[noise_start_idx:noise_end_idx, :]
            denoised = np.stack([
                nr.reduce_noise(y=samples[:, ch], sr=sample_rate,
                                y_noise=noise_sample[:, ch],
                                prop_decrease=prop_decrease)
                for ch in range(channels)
            ], axis=1)
        else:
            noise_sample = samples[noise_start_idx:noise_end_idx]
            denoised = nr.reduce_noise(y=samples, sr=sample_rate,
                                       y_noise=noise_sample,
                                       prop_decrease=prop_decrease)

        sf.write(wav_out, denoised, sample_rate)
        wav_to_mp3(wav_out, output_path)


def denoise_deepfilter(input_path: str, output_path: str, atten_lim_db: float = 100.0):
    """
    Denoise using DeepFilterNet (deep learning, no noise profile needed).

    DeepFilterNet operates at 48 kHz natively; input is resampled automatically.
    On first run it downloads the model weights (~30 MB).

    Args:
        input_path:   Path to the input MP3 file.
        output_path:  Path to save the denoised MP3 file.
        atten_lim_db: Maximum noise attenuation in dB. Lower = more conservative
                      (less risk of speech artefacts). 100 = full suppression.
    """
    try:
        from df.enhance import enhance, init_df, load_audio, save_audio
    except ImportError:
        print("ERROR: deepfilternet not installed. Run: pip install deepfilternet")
        sys.exit(1)

    print(f"  Reducing noise with DeepFilterNet (atten_lim_db: {atten_lim_db})...")

    with tempfile.TemporaryDirectory() as tmp:
        wav_in  = os.path.join(tmp, "input.wav")
        wav_out = os.path.join(tmp, "output.wav")

        model, df_state, _ = init_df()

        # Resample to DeepFilterNet's native rate (48 kHz for DFN2/3)
        mp3_to_wav(input_path, wav_in, sample_rate=df_state.sr())

        audio, _ = load_audio(wav_in, sr=df_state.sr())
        enhanced  = enhance(model, df_state, audio, atten_lim_db=atten_lim_db)
        save_audio(wav_out, enhanced, df_state.sr())

        wav_to_mp3(wav_out, output_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Remove noise from an MP3 file.")
    parser.add_argument("input",  help="Input MP3 file")
    parser.add_argument("output", help="Output MP3 file")
    parser.add_argument("--method", choices=["twopass", "rnnoise", "noisereduce", "deepfilter"], default="deepfilter",
                        help="Denoising method (default: deepfilter)")
    parser.add_argument("--model", default="./sh.rnnn",
                        help="Path to the .rnnn model file for RNNoise (default: ./sh.rnnn)")
    parser.add_argument("--mix", type=float, default=0.8,
                        help="RNNoise blend: 1.0 = full denoise, 0.0 = original (default: 0.8)")
    parser.add_argument("--strength", type=float, default=0.95,
                        help="noisereduce strength 0.0–1.0 (default: 0.95)")
    parser.add_argument("--noise-at", metavar=("mm:ss", "mm:ss"), nargs=2,
                        help="Start and end of the noise reference section, e.g. --noise-at 01:20 01:25")
    parser.add_argument("--silence-threshold", type=float, default=-15.0,
                        help="Volume threshold in dB for silence detection (default: -15)")
    parser.add_argument("--atten-lim", type=float, default=90.0,
                        help="DeepFilterNet max attenuation in dB (default: 90, lower = less aggressive)")

    args = parser.parse_args()

    print(f"Loading: {args.input}")

    if args.method == "twopass":
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            tmp_mp3 = f.name
        try:
            print("[Pass 1/2] RNNoise")
            denoise_rnnoise(args.input, tmp_mp3, model_path=args.model, mix=args.mix)
            print("[Pass 2/2] noisereduce")
            try:
                noise_start, noise_end = resolve_noise_section(
                    tmp_mp3, args.noise_at, args.silence_threshold
                )
            except ValueError as e:
                print(f"ERROR: {e}")
                sys.exit(1)
            denoise_noisereduce(tmp_mp3, args.output,
                                noise_start_sec=noise_start,
                                noise_end_sec=noise_end,
                                prop_decrease=args.strength)
        finally:
            os.unlink(tmp_mp3)

    elif args.method == "rnnoise":
        denoise_rnnoise(args.input, args.output, model_path=args.model, mix=args.mix)

    elif args.method == "noisereduce":
        try:
            noise_start, noise_end = resolve_noise_section(
                args.input, args.noise_at, args.silence_threshold
            )
        except ValueError as e:
            print(f"ERROR: {e}")
            sys.exit(1)
        denoise_noisereduce(args.input, args.output,
                            noise_start_sec=noise_start,
                            noise_end_sec=noise_end,
                            prop_decrease=args.strength)

    elif args.method == "deepfilter":
        denoise_deepfilter(args.input, args.output, atten_lim_db=args.atten_lim)

    print(f"Saved denoised audio to: {args.output}")
