
import whisper
import torch
from pathlib import Path


class MedicalTranscriber:

    def __init__(self, model_name="small.en"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Loading Whisper '{model_name}' on {self.device}...")

        self.model = whisper.load_model(
            model_name,
            device=self.device
        )

        # Neutral medical prompt.
        # Does not contain recording-specific clinical details.
        self.medical_prompt = (
            "Medical clinical dictation. "
            "Transcribe the spoken words accurately. "
            "Use standard medical terminology where appropriate. "
            "Preserve the meaning of the spoken content. "
            "Do not add information that was not spoken."
        )

    def transcribe(self, audio_path):

        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        result = self.model.transcribe(
            str(audio_path),
            language="en",
            fp16=(self.device == "cuda"),
            initial_prompt=self.medical_prompt,
            temperature=0,
            condition_on_previous_text=False
        )

        return result["text"].strip()
