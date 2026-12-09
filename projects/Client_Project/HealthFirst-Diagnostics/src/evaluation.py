import re
import jiwer

class WEREvaluator:

    def normalize(self, text):
        text = text.lower()

        # Normalize specific number formats found in the recordings
        replacements = {
            "type 2": "type two",
            "7.4": "seven point four",
            "1 month": "one month",
            "140": "one hundred forty",
            "90": "ninety",
            "96": "ninety six",
            "22": "twenty two",
            "94%": "ninety four percent",
        }

        for old, new in replacements.items():
            text = re.sub(
                rf"(?<!\w){re.escape(old)}(?!\w)",
                new,
                text
            )

        # Normalize spoken acronym spelling
        text = re.sub(r"\bb\s+n\s+p\b", "bnp", text)

        # Normalize British and American spelling variants
        spelling_variants = {
            "decilitre": "deciliter",
            "millilitre": "milliliter",
            "litre": "liter",
        }

        for old, new in spelling_variants.items():
            text = re.sub(rf"\b{old}\b", new, text)

        # Normalize punctuation and whitespace
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def evaluate(self, reference, hypothesis):
        if not reference.strip():
            raise ValueError("Reference transcript cannot be empty.")

        if not hypothesis.strip():
            raise ValueError("Hypothesis transcript cannot be empty.")

        # Raw WER: original text without normalization
        raw_result = jiwer.process_words(reference, hypothesis)

        # Normalized WER: compare standardized text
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
            ),

            "normalized_substitutions": normalized_result.substitutions,
            "normalized_deletions": normalized_result.deletions,
            "normalized_insertions": normalized_result.insertions,
            "normalized_reference_words": (
                normalized_result.hits
                + normalized_result.substitutions
                + normalized_result.deletions
            )
        }
