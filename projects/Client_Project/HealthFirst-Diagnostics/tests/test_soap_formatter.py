
import pytest

from src.soap_formatter import SOAPFormatter


@pytest.fixture
def formatter():
    return SOAPFormatter()


def test_formatter_initializes_without_api_key(formatter):
    assert formatter is not None


def test_format_note_rejects_non_string_input(formatter):
    with pytest.raises(TypeError, match="Transcript must be a string"):
        formatter.format_note(None)


def test_format_note_rejects_empty_input(formatter):
    with pytest.raises(ValueError, match="Transcript cannot be empty"):
        formatter.format_note("")


def test_format_note_rejects_whitespace_input(formatter):
    with pytest.raises(ValueError, match="Transcript cannot be empty"):
        formatter.format_note("   ")


def test_format_note_generates_four_sections(formatter):
    transcript = (
        "Patient is a 34-year-old female presenting with headache "
        "and nausea. Blood pressure 118 over 76."
    )

    result = formatter.format_note(transcript)

    assert "SUBJECTIVE:" in result
    assert "OBJECTIVE:" in result
    assert "ASSESSMENT:" in result
    assert "PLAN:" in result


def test_symptoms_go_to_subjective(formatter):
    result = formatter.format_note(
        "Patient reports headache and nausea."
    )

    subjective = result.split("OBJECTIVE:")[0]

    assert "headache" in subjective
    assert "nausea" in subjective


def test_measurements_go_to_objective(formatter):
    result = formatter.format_note(
        "Blood pressure 118 over 76."
    )

    objective = result.split("OBJECTIVE:")[1].split("ASSESSMENT:")[0]

    assert "Blood pressure 118 over 76" in objective


def test_missing_sections_are_not_mentioned(formatter):
    result = formatter.format_note(
        "Patient reports headache."
    )

    assert "ASSESSMENT:\nNot mentioned" in result
    assert "PLAN:\nNot mentioned" in result


def test_incomplete_assessment_is_not_interpreted(formatter):
    result = formatter.format_note(
        "Patient has hypertension. Assessment, hype."
    )

    assert "ASSESSMENT:\nNot mentioned" in result


def test_explicit_assessment_is_preserved(formatter):
    result = formatter.format_note(
        "Patient reports headache. Assessment: Migraine."
    )

    assert "ASSESSMENT:\nMigraine." in result


def test_explicit_plan_is_preserved(formatter):
    result = formatter.format_note(
        "Patient reports headache. Plan: Review after seven days."
    )

    assert "PLAN:\nReview after seven days." in result


def test_formatter_does_not_require_groq(formatter):
    assert not hasattr(formatter, "llm")
