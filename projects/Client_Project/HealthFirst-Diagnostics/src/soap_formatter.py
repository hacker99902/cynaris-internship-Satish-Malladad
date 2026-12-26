
import re


class SOAPFormatter:
    """Generate conservative SOAP notes without external APIs."""

    OBJECTIVE_PATTERNS = [
        r"\bblood pressure\s+\d",
        r"\bheart rate\b",
        r"\brespiratory rate\b",
        r"\boxygen saturation\b",
        r"\btemperature\b",
        r"\bhba1c\b",
        r"\bfasting glucose\b",
        r"\bbnp\b",
        r"\bfsh\b",
        r"\bexamination shows\b",
        r"\bexamination revealed\b",
        r"\bexamination is\b",
        r"\bappears\b",
        r"\bnoted\b",
        r"\bpositive\b",
        r"\bintact\b",
        r"\bdullness to percussion\b",
        r"\breduced air entry\b",
        r"\bexudate\b",
        r"\bdipstick\b",
        r"\bjugular venous distension\b",
        r"\belevated at\b",
        r"\bpercussion\b",
        r"\bpoint tenderness\b",
    ]

    INCOMPLETE_TERMS = {
        "hype",
        "hyper",
        "hypo",
    }

    def __init__(self):
        # No API key, network connection, or external model required.
        pass

    def _split_sentences(self, transcript):
        """Split transcript into non-empty sentences."""
        parts = re.split(r"(?<=[.!?])\s+", transcript.strip())
        return [part.strip() for part in parts if part.strip()]

    def _is_incomplete(self, sentence):
        """Reject obvious cut-off fragments."""
        text = sentence.strip()

        if not text:
            return True

        # Reject very short, cut-off transcript fragments.
        fragment = text.rstrip(".!?").strip()

        if len(fragment) <= 2:
            return True

        # Reject sentences ending with unfinished punctuation or connectors.
        if text.endswith(("...", "—", "-", ",")):
            return True

        # Reject explicitly incomplete assessment/plan labels.
        if re.fullmatch(
            r"(assessment|diagnosis|plan)\s*[,.:]?\s*",
            text,
            flags=re.IGNORECASE,
        ):
            return True

        return False

    def _classify_sentence(self, sentence):
        """
        Classify only clear, explicitly documented information.
        Unknown statements are retained under Subjective rather than
        being turned into unsupported diagnoses or treatment plans.
        """
        text = sentence.strip()
        lower = text.lower()

        if self._is_incomplete(text):
            return None

        # Assessment requires an explicit, complete clinician label.
        assessment_match = re.match(
            r"^(assessment|clinical impression|diagnosis)\s*:\s*(.+)$",
            text,
            flags=re.IGNORECASE,
        )

        if assessment_match:
            content = assessment_match.group(2).strip()
            normalized = content.rstrip(".!?").lower()

            if (
                content
                and normalized not in self.INCOMPLETE_TERMS
                and not self._is_incomplete(content)
            ):
                return "ASSESSMENT", content

            return None

        # Plan requires an explicit Plan label.
        plan_match = re.match(
            r"^plan\s*:\s*(.+)$",
            text,
            flags=re.IGNORECASE,
        )

        if plan_match:
            content = plan_match.group(1).strip()

            if content and not self._is_incomplete(content):
                return "PLAN", content

            return None

        # Objective findings and measurements.
        if any(
            re.search(pattern, lower)
            for pattern in self.OBJECTIVE_PATTERNS
        ):
            return "OBJECTIVE", text

        # Do not interpret partial assessment words as diagnoses.
        if re.match(
            r"^(assessment|diagnosis|clinical impression)\b",
            lower,
        ):
            return None

        # Do not infer a plan from phrases such as "routine follow-up".
        # Only an explicitly labelled Plan is accepted.
        return "SUBJECTIVE", text

    def format_note(self, transcript):
        if not isinstance(transcript, str):
            raise TypeError("Transcript must be a string")

        if not transcript.strip():
            raise ValueError("Transcript cannot be empty")

        sections = {
            "SUBJECTIVE": [],
            "OBJECTIVE": [],
            "ASSESSMENT": [],
            "PLAN": [],
        }

        for sentence in self._split_sentences(transcript):
            result = self._classify_sentence(sentence)

            if result is None:
                continue

            section, content = result
            sections[section].append(content)

        output = []

        for section, entries in sections.items():
            content = "\n".join(entries) if entries else "Not mentioned"
            output.append(f"{section}:\n{content}")

        return "\n\n".join(output)


if __name__ == "__main__":
    formatter = SOAPFormatter()

    sample_transcript = (
        "Patient is a 34-year-old female presenting with acute "
        "headache and nausea. No fever or neck stiffness. "
        "Blood pressure 118 over 76."
    )

    print("\n========== SOAP NOTE ==========\n")
    print(formatter.format_note(sample_transcript))
