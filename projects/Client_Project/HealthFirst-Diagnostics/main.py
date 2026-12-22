import argparse
import csv
from pathlib import Path
from src.pipeline import MedicalTranscriptionPipeline

AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".mpeg", ".mpga"
}

def process_single(pipeline, audio_path, output_dir):
    result = pipeline.process(
        audio_path=audio_path,
        output_dir=output_dir
    )
    return result

def process_batch(pipeline, audio_dir, output_dir):
    if not audio_dir.is_dir():
        raise FileNotFoundError(
            f"Audio directory not found: {audio_dir}"
        )

    audio_files = sorted(
        path for path in audio_dir.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )

    if not audio_files:
        raise ValueError(f"No supported audio files found in {audio_dir}")

    results = []

    print(f"\nFound {len(audio_files)} audio files.")

    for index, audio_path in enumerate(audio_files, start=1):
        print(f"\nProcessing {index}/{len(audio_files)}: {audio_path.name}")

        try:
            result = pipeline.process(
                audio_path=audio_path,
                output_dir=output_dir
            )

            results.append({
                "audio_file": audio_path.name,
                "status": "SUCCESS",
                "raw_file": result["raw_file"],
                "cleaned_file": result["cleaned_file"],
                "soap_file": result["soap_file"],
                "error": ""
            })

        except Exception as error:
            print(f"Processing failed: {error}")

            results.append({
                "audio_file": audio_path.name,
                "status": "FAILED",
                "raw_file": "",
                "cleaned_file": "",
                "soap_file": "",
                "error": str(error)
            })

    summary_file = output_dir / "batch_summary.csv"
    summary_file.parent.mkdir(parents=True, exist_ok=True)

    with summary_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "audio_file",
                "status",
                "raw_file",
                "cleaned_file",
                "soap_file",
                "error"
            ]
        )
        writer.writeheader()
        writer.writerows(results)

    successful = sum(item["status"] == "SUCCESS" for item in results)
    failed = len(results) - successful

    print("\n========== BATCH SUMMARY ==========")
    print(f"Total recordings: {len(audio_files)}")
    print(f"Successful:       {successful}")
    print(f"Failed:           {failed}")
    print(f"Summary CSV:      {summary_file}")

    if failed:
        raise RuntimeError(
            f"{failed} recording(s) failed. Check the batch summary."
        )

def main():
    parser = argparse.ArgumentParser(
        description=(
            "HealthFirst Diagnostics: End-to-end medical "
            "audio transcription, cleaning and SOAP generation."
        )
    )

    parser.add_argument(
        "audio",
        type=Path,
        nargs="?",
        help="Audio file to process (single-file mode)"
    )

    parser.add_argument(
        "--batch",
        action="store_true",
        help="Process all supported audio files in an audio directory"
    )

    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=Path("data/audio"),
        help="Input directory for batch mode (default: data/audio)"
    )

    parser.add_argument(
        "--model",
        default="small",
        choices=["tiny", "tiny.en", "base", "base.en",
                 "small", "small.en", "medium", "medium.en"],
        help="Whisper model (default: small)"
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Output directory (default: outputs)"
    )

    args = parser.parse_args()

    if args.batch and args.audio is not None:
        parser.error("Do not provide an audio file together with --batch.")

    if not args.batch and args.audio is None:
        parser.error("Provide an audio file or use --batch.")

    if not args.batch and not args.audio.is_file():
        parser.error(f"Audio file does not exist: {args.audio}")

    try:
        print("Initializing HealthFirst Diagnostics pipeline...")
        pipeline = MedicalTranscriptionPipeline(
            model_name=args.model
        )

        if args.batch:
            process_batch(
                pipeline=pipeline,
                audio_dir=args.audio_dir,
                output_dir=args.output_dir
            )
        else:
            process_single(
                pipeline=pipeline,
                audio_path=args.audio,
                output_dir=args.output_dir
            )

        print("\nCLI workflow completed.")

    except Exception as error:
        parser.exit(
            status=1,
            message=f"\nProcessing failed: {error}\n"
        )

if __name__ == "__main__":
    main()