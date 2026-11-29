
import re


class MedicalTextCleaner:

    def __init__(self):
        self.abbreviations = {
            "bp": "blood pressure",
            "hr": "heart rate",
            "rr": "respiratory rate",
            "temp": "temperature",
            "spo2": "oxygen saturation",
            "sob": "shortness of breath",
            "htn": "hypertension",
            "dm": "diabetes mellitus",
            "cad": "coronary artery disease",
            "c/o": "complains of",
            "h/o": "history of",
            "f/h": "family history of",
            "r/o": "rule out"
        }

    def clean(self, text):
        if not isinstance(text, str):
            raise TypeError("Input must be a string")

        cleaned_text = text.strip()

        # Expand medical abbreviations
        for abbreviation, expansion in self.abbreviations.items():
            pattern = r"\b" + re.escape(abbreviation) + r"\b"

            cleaned_text = re.sub(
                pattern,
                expansion,
                cleaned_text,
                flags=re.IGNORECASE
            )

        # Normalize extra whitespace
        cleaned_text = re.sub(r"\s+", " ", cleaned_text)

        return cleaned_text.strip()


if __name__ == "__main__":
    cleaner = MedicalTextCleaner()

    sample = "Patient c/o SOB. H/O HTN. BP is elevated."

    print("Original:", sample)
    print("Cleaned:", cleaner.clean(sample))
