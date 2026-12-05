from pathlib import Path
import csv
from src.pipeline import MedicalTranscriptionPipeline

def batch_process(model_name="small"):

    audio_dir = Path("data/audio")
    soap_dir = Path("outputs/soap_notes")
    soap_dir.mkdir(parents=True, exist_ok=True)

    audio_extensions = {
        ".mp3", ".wav", ".m4a", ".flac", ".ogg"
    }

    if not audio_dir.exists():
        raise FileNotFoundError(
            f"Audio directory not found: {audio_dir}"
        )

    audio_files = sorted(
        file for file in audio_dir.iterdir()
        if file.is_file()
        and file.suffix.lower() in audio_extensions
    )

    if not audio_files:
        print("No audio files found.")
        return

    print(f"Found {len(audio_files)} audio files.")

    # Initialize Whisper and Groq only once.
    pipeline = MedicalTranscriptionPipeline(
        model_name=model_name
    )

    results = []

    for index, audio_file in enumerate(audio_files, start=1):

        print(f"\n{'=' * 60}")
        print(
            f"Processing {index}/{len(audio_files)}: "
            f"{audio_file.name}"
        )
        print("=" * 60)

        try:
            result = pipeline.process(audio_file)

            # Ensure SOAP note is saved in its separate folder.
            soap_file = soap_dir / f"{audio_file.stem}_soap.txt"

            soap_file.write_text(
                result["soap_note"],
                encoding="utf-8"
            )

            results.append({
                "audio_file": audio_file.name,
                "status": "SUCCESS",
                "raw_file": result["raw_file"],
                "cleaned_file": result["cleaned_file"],
                "soap_file": str(soap_file),
                "error": ""
            })

        except Exception as error:

            print(f"ERROR: {error}")

            results.append({
                "audio_file": audio_file.name,
                "status": "FAILED",
                "raw_file": "",
                "cleaned_file": "",
                "soap_file": "",
                "error": str(error)
            })

    # Save batch processing summary.
    csv_file = Path("outputs/batch_soap_summary.csv")
    csv_file.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "audio_file",
        "status",
        "raw_file",
        "cleaned_file",
        "soap_file",
        "error"
    ]

    with csv_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    successful = sum(
        item["status"] == "SUCCESS"
        for item in results
    )

    failed = len(results) - successful

    print("\n========== BATCH SUMMARY ==========")
    print(f"Total recordings : {len(audio_files)}")
    print(f"Successful       : {successful}")
    print(f"Failed           : {failed}")
    print(f"SOAP notes folder: {soap_dir}")
    print(f"Summary CSV      : {csv_file}")


if __name__ == "__main__":
    batch_process(model_name="small")
