
import argparse
from pathlib import Path

from src.transcriber import MedicalTranscriber
from src.medical_cleaner import MedicalTextCleaner


AUDIO_DIR = Path("data/audio")
OUTPUT_DIR = Path("outputs/transcripts")


def batch_transcribe(model_name="small.en"):

    if not AUDIO_DIR.is_dir():
        raise FileNotFoundError(
            f"Audio directory not found: {AUDIO_DIR}"
        )

    audio_extensions = {
        ".wav", ".mp3", ".m4a", ".flac",
        ".ogg", ".mpeg", ".mpga", ".webm"
    }

    audio_files = sorted(
        file for file in AUDIO_DIR.iterdir()
        if file.is_file()
        and file.suffix.lower() in audio_extensions
    )

    if not audio_files:
        print("No audio files found.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(audio_files)} audio files.")
    print(f"Loading Whisper model: {model_name}\n")

    # Load the model only once
    transcriber = MedicalTranscriber(
        model_name=model_name
    )

    cleaner = MedicalTextCleaner()

    successful = 0
    failed = []

    for index, audio_path in enumerate(audio_files, start=1):

        print(f"\n{'=' * 55}")
        print(
            f"[{index}/{len(audio_files)}] "
            f"Processing: {audio_path.name}"
        )
        print("=" * 55)

        try:

            raw_transcript = transcriber.transcribe(
                audio_path
            )

            cleaned_transcript = cleaner.clean(
                raw_transcript
            )

            raw_file = (
                OUTPUT_DIR /
                f"{audio_path.stem}_raw.txt"
            )

            cleaned_file = (
                OUTPUT_DIR /
                f"{audio_path.stem}_cleaned.txt"
            )

            raw_file.write_text(
                raw_transcript,
                encoding="utf-8"
            )

            cleaned_file.write_text(
                cleaned_transcript,
                encoding="utf-8"
            )

            print("\nRAW TRANSCRIPT:")
            print(raw_transcript)

            print("\nCLEANED TRANSCRIPT:")
            print(cleaned_transcript)

            print(f"\nSaved: {raw_file}")
            print(f"Saved: {cleaned_file}")

            successful += 1

        except Exception as error:

            print(
                f"ERROR processing {audio_path.name}: {error}"
            )

            failed.append(audio_path.name)

    print("\n" + "=" * 55)
    print("BATCH TRANSCRIPTION SUMMARY")
    print("=" * 55)

    print(f"Total audio files: {len(audio_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(failed)}")

    if failed:
        print("\nFailed files:")

        for filename in failed:
            print(f"- {filename}")

    print(f"\nTranscripts saved in: {OUTPUT_DIR}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="HealthFirst Diagnostics batch transcription"
    )

    parser.add_argument(
        "--model",
        default="small.en",
        choices=[
            "tiny",
            "base",
            "small",
            "small.en",
            "medium"
        ]
    )

    args = parser.parse_args()

    batch_transcribe(
        model_name=args.model
    )
