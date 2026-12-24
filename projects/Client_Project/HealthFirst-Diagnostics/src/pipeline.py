
from pathlib import Path

from src.transcriber import MedicalTranscriber
from src.medical_cleaner import MedicalTextCleaner
from src.soap_formatter import SOAPFormatter


class MedicalTranscriptionPipeline:

    def __init__(self, model_name="base"):

        self.transcriber = MedicalTranscriber(model_name)
        self.cleaner = MedicalTextCleaner()
        self.soap_formatter = SOAPFormatter()

    def process(self, audio_path, output_dir="outputs"):

        audio_path = Path(audio_path)
        output_dir = Path(output_dir)

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        transcript_dir = output_dir / "transcripts"
        soap_dir = output_dir / "soap_notes"

        transcript_dir.mkdir(parents=True, exist_ok=True)
        soap_dir.mkdir(parents=True, exist_ok=True)

        print("\n[1/4] Transcribing audio...")
        raw_transcript = self.transcriber.transcribe(audio_path)

        print("\n[2/4] Cleaning medical terminology...")
        cleaned_transcript = self.cleaner.clean(raw_transcript)

        print("\n[3/4] Generating SOAP note using offline formatter...")
        soap_note = self.soap_formatter.format_note(cleaned_transcript)

        print("\n[4/4] Saving outputs...")

        raw_file = transcript_dir / f"{audio_path.stem}_raw.txt"
        cleaned_file = transcript_dir / f"{audio_path.stem}_cleaned.txt"
        soap_file = soap_dir / f"{audio_path.stem}_soap.txt"

        raw_file.write_text(raw_transcript, encoding="utf-8")
        cleaned_file.write_text(cleaned_transcript, encoding="utf-8")
        soap_file.write_text(soap_note, encoding="utf-8")

        print("\n========== PROCESSING COMPLETE ==========")
        print(f"Raw transcript:     {raw_file}")
        print(f"Cleaned transcript: {cleaned_file}")
        print(f"SOAP note:          {soap_file}")

        return {
            "raw_transcript": raw_transcript,
            "cleaned_transcript": cleaned_transcript,
            "soap_note": soap_note,
            "raw_file": str(raw_file),
            "cleaned_file": str(cleaned_file),
            "soap_file": str(soap_file)
        }
