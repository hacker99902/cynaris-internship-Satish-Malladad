from pathlib import Path
from src.transcriber import MedicalTranscriber
from src.medical_cleaner import MedicalTextCleaner
from src.soap_formatter import SOAPFormatter


class MedicalTranscriptionPipeline:

    def __init__(self, model_name="base"):

        self.transcriber = MedicalTranscriber(model_name)
        self.cleaner = MedicalTextCleaner()
        self.soap_formatter = SOAPFormatter()

    def process(self, audio_path):

        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        # Step 1: Transcription
        print("\n[1/4] Transcribing audio...")

        raw_transcript = self.transcriber.transcribe(audio_path)

        # Step 2: Medical terminology cleaning
        print("\n[2/4] Cleaning medical terminology...")

        cleaned_transcript = self.cleaner.clean(raw_transcript)

        # Step 3: SOAP note generation
        print("\n[3/4] Generating SOAP note using Groq...")

        soap_note = self.soap_formatter.format_note(
            cleaned_transcript
        )

        # Step 4: Save outputs in separate folders
        print("\n[4/4] Saving outputs...")

        # Raw and cleaned transcripts
        transcript_dir = Path("outputs/transcripts")
        transcript_dir.mkdir(parents=True, exist_ok=True)

        raw_file = transcript_dir / f"{audio_path.stem}_raw.txt"
        cleaned_file = transcript_dir / f"{audio_path.stem}_cleaned.txt"

        # SOAP notes
        soap_dir = Path("outputs/soap_notes")
        soap_dir.mkdir(parents=True, exist_ok=True)

        soap_file = soap_dir / f"{audio_path.stem}_soap.txt"

        # Save raw transcript
        raw_file.write_text(
            raw_transcript,
            encoding="utf-8"
        )

        # Save cleaned transcript
        cleaned_file.write_text(
            cleaned_transcript,
            encoding="utf-8"
        )

        # Save SOAP note
        soap_file.write_text(
            soap_note,
            encoding="utf-8"
        )

        # Display results
        print("\n========== RAW TRANSCRIPT ==========")
        print(raw_transcript)

        print("\n========== CLEANED TRANSCRIPT ==========")
        print(cleaned_transcript)

        print("\n========== SOAP NOTE ==========")
        print(soap_note)

        print("\n========== SAVED FILES ==========")
        print(f"Raw transcript: {raw_file}")
        print(f"Cleaned transcript: {cleaned_file}")
        print(f"SOAP note: {soap_file}")

        return {
            "raw_transcript": raw_transcript,
            "cleaned_transcript": cleaned_transcript,
            "soap_note": soap_note,
            "raw_file": str(raw_file),
            "cleaned_file": str(cleaned_file),
            "soap_file": str(soap_file)
        }
