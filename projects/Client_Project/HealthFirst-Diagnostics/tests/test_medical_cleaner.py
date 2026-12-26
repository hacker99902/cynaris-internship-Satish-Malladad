import pytest

from src.medical_cleaner import MedicalTextCleaner


@pytest.fixture
def cleaner():
    return MedicalTextCleaner()


def test_expand_medical_abbreviations(cleaner):
    text = "Patient c/o SOB. H/O HTN."
    result = cleaner.clean(text)

    assert "complains of shortness of breath" in result
    assert "History of hypertension" in result


def test_normalize_bnp(cleaner):
    result = cleaner.clean("BNP is elevated.")
    separated_result = cleaner.clean("B N P is elevated.")

    assert result == "BNP is elevated."
    assert separated_result == "BNP is elevated."


def test_correct_talofibular_spelling(cleaner):
    result = cleaner.clean(
        "Point tenderness over anterior telophibular ligament."
    )

    assert "talofibular ligament" in result
    assert "telophibular" not in result


def test_correct_known_spelling_errors(cleaner):
    result = cleaner.clean(
        "Patient has hypertention and tachicardia."
    )

    assert "hypertension" in result
    assert "tachycardia" in result


def test_normalize_whitespace(cleaner):
    result = cleaner.clean("Patient   has   fever.")

    assert result == "Patient has fever."


def test_empty_input(cleaner):
    assert cleaner.clean("") == ""
    assert cleaner.clean("   ") == ""


def test_invalid_input(cleaner):
    with pytest.raises(TypeError):
        cleaner.clean(None)

    with pytest.raises(TypeError):
        cleaner.clean(123)
