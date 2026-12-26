
def convert_units(value: float, from_unit: str, to_unit: str) -> float:
    """Convert supported length, weight and temperature units."""

    from_unit = from_unit.lower().strip()
    to_unit = to_unit.lower().strip()

    # Length conversions use metres as the base unit
    length = {
        "m": 1,
        "km": 1000,
        "cm": 0.01,
        "mm": 0.001,
        "mile": 1609.344,
        "ft": 0.3048,
    }

    # Weight conversions use kilograms as the base unit
    weight = {
        "kg": 1,
        "g": 0.001,
        "mg": 0.000001,
        "lb": 0.45359237,
    }

    if from_unit in length and to_unit in length:
        return value * length[from_unit] / length[to_unit]

    if from_unit in weight and to_unit in weight:
        return value * weight[from_unit] / weight[to_unit]

    # Temperature conversions
    if from_unit == "c" and to_unit == "f":
        return (value * 9 / 5) + 32

    if from_unit == "f" and to_unit == "c":
        return (value - 32) * 5 / 9

    if from_unit == "c" and to_unit == "k":
        return value + 273.15

    if from_unit == "k" and to_unit == "c":
        return value - 273.15

    if from_unit == to_unit:
        return value

    raise ValueError("Unsupported unit conversion")
