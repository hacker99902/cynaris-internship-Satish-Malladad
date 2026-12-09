import argparse
from pathlib import Path
from src.pipeline import MedicalTranscriptionPipeline

def main():

    parser = argparse.ArgumentParser(
        description=(
            "HealthFirst Diagnostics - "
            "Medical Audio Transcription and SOAP Generation"
        )
    )

    parser.add_argument(
        "audio",
        type=Path,
        help="Path to the medical audio file"
    )

    parser.add_argument(
        "--model",
        default="small",
        choices=["tiny", "base", "small", "medium"],
        help="Whisper model size (default: small)"
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for saving transcripts and SOAP notes"
    )

    args = parser.parse_args()

    if not args.audio.is_file():
        parser.error(f"Audio file does not exist: {args.audio}")

    try:
        pipeline = MedicalTranscriptionPipeline(
            model_name=args.model
        )

        pipeline.process(
            audio_path=args.audio,
            output_dir=args.output_dir
        )

    except Exception as error:
        parser.exit(
            status=1,
            message=f"\nProcessing failed: {error}\n"
        )

if __name__ == "__main__":
    main()
