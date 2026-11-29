import argparse
from pathlib import Path
from src.pipeline import MedicalTranscriptionPipeline

def main():
    parser = argparse.ArgumentParser(
        description="HealthFirst Diagnostics - Medical Transcription CLI"
    )

    parser.add_argument(
        "audio",
        help="Path to the medical audio file"
    )

    parser.add_argument(
        "--model",
        default="base",
        choices=["tiny", "base", "small", "medium"],
        help="Whisper model size (default: base)"
    )

    args = parser.parse_args()

    audio_path = Path(args.audio)

    if not audio_path.is_file():
        parser.error(f"Audio file does not exist: {audio_path}")

    pipeline = MedicalTranscriptionPipeline(
        model_name=args.model
    )

    pipeline.process(audio_path)


if __name__ == "__main__":
    main()
