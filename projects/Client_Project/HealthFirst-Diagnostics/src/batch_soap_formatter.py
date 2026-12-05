
from pathlib import Path
import csv

from src.soap_formatter import SOAPFormatter


def batch_format_soap():

    transcript_dir = Path("outputs/transcripts")
    soap_dir = Path("outputs/soap_notes")

    soap_dir.mkdir(parents=True, exist_ok=True)

    cleaned_files = sorted(
        transcript_dir.glob("*_cleaned.txt")
    )

    if not cleaned_files:
        print("No cleaned transcripts found.")
        return

    print(f"Found {len(cleaned_files)} cleaned transcripts.")

    formatter = SOAPFormatter()
    results = []

    for index, transcript_file in enumerate(cleaned_files, start=1):

        print(f"\nProcessing {index}/{len(cleaned_files)}: {transcript_file.name}")

        try:
            cleaned_transcript = transcript_file.read_text(
                encoding="utf-8"
            )

            soap_note = formatter.format_note(cleaned_transcript)

            soap_file = soap_dir / (
                transcript_file.name.replace("_cleaned.txt", "_soap.txt")
            )

            soap_file.write_text(
                soap_note,
                encoding="utf-8"
            )

            results.append({
                "transcript": transcript_file.name,
                "status": "SUCCESS",
                "soap_file": str(soap_file),
                "error": ""
            })

            print(soap_note)

        except Exception as error:

            print(f"ERROR: {error}")

            results.append({
                "transcript": transcript_file.name,
                "status": "FAILED",
                "soap_file": "",
                "error": str(error)
            })

    summary_file = Path("outputs/batch_soap_formatter_summary.csv")

    with summary_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "transcript",
                "status",
                "soap_file",
                "error"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    successful = sum(
        result["status"] == "SUCCESS"
        for result in results
    )

    failed = len(results) - successful

    print("\n========== FINAL BATCH SUMMARY ==========")
    print(f"Total transcripts: {len(cleaned_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"SOAP notes: {soap_dir}")
    print(f"Summary: {summary_file}")


if __name__ == "__main__":
    batch_format_soap()
