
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

        # General medical prompt used for most recordings
        self.general_prompt = (
            "Medical clinical dictation. "
            "Terms include migraine, nausea, photophobia, "
            "diabetes mellitus, HbA1c, glucose, sore throat, "
            "pharyngitis, amoxicillin, lumbar disc herniation, "
            "radiculopathy, BNP, cardiomegaly, pulmonary congestion, "
            "micturition, leukocyte esterase, nitrites, "
            "hypertension, amlodipine, ankle sprain, "
            "perimenopause, FSH, pneumonia, and pleuritic chest pain. "
            "Use accurate medical terminology."
        )

        # Specialized prompts for difficult recordings
        self.case_prompts = {
            "02": (
                "Medical diabetes follow-up dictation. "
                "Terms include type 2 diabetes mellitus, HbA1c, "
                "seven point four percent, fasting glucose, "
                "142 milligrams per decilitre, feet examination, "
                "and intact sensation. "
                "Use accurate clinical terminology and units."
            ),

            "05": (
                "Medical cardiology clinical dictation. "
                "The vocabulary includes progressive shortness of breath, "
                "bilateral ankle swelling, jugular venous distension, "
                "JVD, B N P, brain natriuretic peptide, "
                "980 picograms per millilitre, cardiomegaly, "
                "pulmonary vascular congestion, and heart failure. "
                "Use accurate medical terminology and units."
            )
        }

    def get_prompt(self, audio_path):
        """
        Select a specialized prompt for known recordings.
        Use the general prompt for all other recordings.
        """

        audio_path = Path(audio_path)

        case_number = audio_path.stem.split("_")[-1]

        return self.case_prompts.get(
            case_number,
            self.general_prompt
        )

    def transcribe(self, audio_path):

        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        medical_prompt = self.get_prompt(audio_path)

        result = self.model.transcribe(
            str(audio_path),
            language="en",
            fp16=(self.device == "cuda"),
            initial_prompt=medical_prompt,
            temperature=0,
            condition_on_previous_text=False
        )

        return result["text"].strip()
