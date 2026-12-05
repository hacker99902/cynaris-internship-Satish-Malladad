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

        # Only high-confidence spelling corrections.
        self.spelling_corrections = {
            "telofibular": "talofibular",
            "hypertention": "hypertension",
            "tachicardia": "tachycardia",
            "diabates": "diabetes",
            "pnuemonia": "pneumonia"
        }

    def expand_abbreviations(self, text):

        for abbreviation, expansion in self.abbreviations.items():

            pattern = (
                r"(?<!\w)"
                + re.escape(abbreviation)
                + r"(?!\w)"
            )

            text = re.sub(
                pattern,
                expansion,
                text,
                flags=re.IGNORECASE
            )

        return text

    def correct_spelling(self, text):

        for incorrect, correct in self.spelling_corrections.items():

            pattern = (
                r"\b"
                + re.escape(incorrect)
                + r"\b"
            )

            text = re.sub(
                pattern,
                correct,
                text,
                flags=re.IGNORECASE
            )

        return text

    def clean(self, text):

        if not isinstance(text, str):
            raise TypeError("Input must be a string")

        cleaned_text = text.strip()

        # Step 1: Expand medical abbreviations.
        cleaned_text = self.expand_abbreviations(cleaned_text)

        # Step 2: Correct known spelling errors.
        cleaned_text = self.correct_spelling(cleaned_text)

        # Step 3: Normalize whitespace.
        cleaned_text = re.sub(r"\s+", " ", cleaned_text)

        # Step 4: Capitalize the first letter of each sentence.
        cleaned_text = re.sub(
            r"([.!?]\s+)([a-z])",
            lambda match: match.group(1) + match.group(2).upper(),
            cleaned_text
        )

        return cleaned_text.strip()


if __name__ == "__main__":

    cleaner = MedicalTextCleaner()

    sample = (
        "Patient c/o SOB. H/O HTN. "
        "Point tenderness over anterior telofibular ligament."
    )

    print("Original:", sample)
    print("Cleaned:", cleaner.clean(sample))
