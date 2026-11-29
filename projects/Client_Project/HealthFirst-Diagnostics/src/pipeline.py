
from pathlib import Path

from src.transcriber import MedicalTranscriber
from src.medical_cleaner import MedicalTextCleaner


class MedicalTranscriptionPipeline:

    def __init__(self, model_name="base"):
        self.transcriber = MedicalTranscriber(model_name)
        self.cleaner = MedicalTextCleaner()

    def process(self, audio_path):
        audio_path = Path(audio_path)

        print("\n[1/3] Transcribing audio...")
        raw_transcript = self.transcriber.transcribe(audio_path)

        print("[2/3] Cleaning medical terminology...")
        cleaned_transcript = self.cleaner.clean(raw_transcript)

        print("[3/3] Saving transcripts...")

        output_dir = Path("outputs/transcripts")
        output_dir.mkdir(parents=True, exist_ok=True)

        raw_file = output_dir / f"{audio_path.stem}_raw.txt"
        cleaned_file = output_dir / f"{audio_path.stem}_cleaned.txt"

        raw_file.write_text(raw_transcript, encoding="utf-8")
        cleaned_file.write_text(cleaned_transcript, encoding="utf-8")

        print("\n========== RESULTS ==========")
        print("\nRAW TRANSCRIPT:")
        print(raw_transcript)

        print("\nCLEANED TRANSCRIPT:")
        print(cleaned_transcript)

        print(f"\nRaw transcript saved: {raw_file}")
        print(f"Cleaned transcript saved: {cleaned_file}")

        return {
            "raw_transcript": raw_transcript,
            "cleaned_transcript": cleaned_transcript,
            "raw_file": str(raw_file),
            "cleaned_file": str(cleaned_file)
        }
