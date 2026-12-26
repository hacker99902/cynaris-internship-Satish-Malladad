
import pytest

from app.tools.unit_converter import convert_units


@pytest.mark.parametrize(
    "value, from_unit, to_unit, expected",
    [
        (1, "km", "m", 1000),
        (1000, "m", "km", 1),
        (1, "mile", "km", 1.609344),
        (1, "ft", "m", 0.3048),
        (100, "cm", "m", 1),
        (1, "kg", "g", 1000),
        (1000, "g", "kg", 1),
        (1, "lb", "kg", 0.45359237),
        (1000, "mg", "g", 1),
        (0, "c", "f", 32),
        (100, "c", "f", 212),
        (32, "f", "c", 0),
        (0, "c", "k", 273.15),
        (273.15, "k", "c", 0),
        (10, "km", "km", 10),
    ],
)
def test_valid_conversions(value, from_unit, to_unit, expected):
    result = convert_units(value, from_unit, to_unit)

    assert result == pytest.approx(expected)


def test_unit_names_are_case_insensitive():
    assert convert_units(1, "KM", "M") == pytest.approx(1000)


def test_unit_names_ignore_surrounding_spaces():
    assert convert_units(1, " km ", " m ") == pytest.approx(1000)


@pytest.mark.parametrize(
    "value, from_unit, to_unit",
    [
        (10, "km", "kg"),
        (10, "kg", "mile"),
        (10, "xyz", "m"),
        (10, "m", "xyz"),
        (10, "c", "m"),
    ],
)
def test_unsupported_conversions(value, from_unit, to_unit):
    with pytest.raises(ValueError, match="Unsupported unit conversion"):
        convert_units(value, from_unit, to_unit)
