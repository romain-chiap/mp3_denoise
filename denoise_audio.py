#!/usr/bin/env python3
"""
MP3 noise removal using DeepFilterNet.

Install dependencies:
    pip install deepfilternet
    brew install ffmpeg
"""

import sys
import subprocess
import tempfile
import os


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


def denoise(input_path: str, output_path: str, atten_lim_db: float = 90.0):
    """
    Denoise an MP3 using DeepFilterNet.

    DeepFilterNet operates at 48 kHz natively; input is resampled automatically.
    On first run it downloads the model weights (~30 MB).

    Args:
        input_path:   Path to the input MP3 file.
        output_path:  Path to save the denoised MP3 file.
        atten_lim_db: Maximum noise attenuation in dB. Lower = more conservative
                      (less risk of speech artefacts). Default: 90.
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

    parser = argparse.ArgumentParser(description="Remove noise from an MP3 file using DeepFilterNet.")
    parser.add_argument("input",  help="Input MP3 file")
    parser.add_argument("output", help="Output MP3 file")
    parser.add_argument("--atten-lim", type=float, default=90.0,
                        help="Max attenuation in dB (default: 90, lower = less aggressive)")

    args = parser.parse_args()

    print(f"Loading: {args.input}")
    denoise(args.input, args.output, atten_lim_db=args.atten_lim)
    print(f"Saved denoised audio to: {args.output}")
