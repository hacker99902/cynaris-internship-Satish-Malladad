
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

        self.medical_prompt = (
            "Clinical dictation vocabulary: HbA1c, diabetes, "
            "fasting glucose, milligrams, decilitre. "
            "Write the spoken words faithfully. "
            "Preserve number words as spoken. "
            "Do not summarize, omit, or add content."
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
            beam_size=5,
            condition_on_previous_text=False,
            compression_ratio_threshold=2.4,
            logprob_threshold=-1.0,
            no_speech_threshold=0.6
        )

        return result["text"].strip()
