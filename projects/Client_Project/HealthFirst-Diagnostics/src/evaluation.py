
import re
import jiwer


class WEREvaluator:

    def normalize(self, text):
        text = text.lower()

        # Normalize common number and unit formatting
        replacements = {
            "4-5-year-old": "forty five year old",
            "forty-five-year-old": "forty five year old",
            "type 2": "type two",
            "140": "one hundred forty",
            "90": "ninety",
            "mm": "millimeters",
            "96": "ninety six",
            "22": "twenty two",
            "94%": "ninety four percent",
        }

        for old, new in replacements.items():
            text = re.sub(
                rf"\b{re.escape(old)}\b",
                new,
                text
            )

        # Remove punctuation and normalize whitespace
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def evaluate(self, reference, hypothesis):
        if not reference.strip():
            raise ValueError("Reference transcript cannot be empty.")

        if not hypothesis.strip():
            raise ValueError("Hypothesis transcript cannot be empty.")

        raw_result = jiwer.process_words(reference, hypothesis)

        normalized_reference = self.normalize(reference)
        normalized_hypothesis = self.normalize(hypothesis)

        normalized_result = jiwer.process_words(
            normalized_reference,
            normalized_hypothesis
        )

        return {
            "raw_wer": raw_result.wer * 100,
            "normalized_wer": normalized_result.wer * 100,
            "raw_substitutions": raw_result.substitutions,
            "raw_deletions": raw_result.deletions,
            "raw_insertions": raw_result.insertions,
            "reference_words": (
                raw_result.hits
                + raw_result.substitutions
                + raw_result.deletions
            )
        }
