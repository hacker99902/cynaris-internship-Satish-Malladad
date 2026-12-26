
import pytest

from app.tools.calculator import calculate


# Successful calculations
@pytest.mark.parametrize(
    "expression, expected",
    [
        ("10 + 5", 15),
        ("20 - 8", 12),
        ("6 * 7", 42),
        ("20 / 4", 5),
        ("17 // 5", 3),
        ("17 % 5", 2),
        ("2 ** 3", 8),
        ("-5 + 10", 5),
        ("+5", 5),
        ("(10 + 5) * 2", 30),
        ("2.5 * 4", 10),
    ],
)
def test_valid_calculations(expression, expected):
    assert calculate(expression) == expected


# Division by zero
def test_division_by_zero():
    with pytest.raises(ValueError, match="Cannot divide by zero"):
        calculate("10 / 0")


# Invalid expressions
@pytest.mark.parametrize(
    "expression",
    [
        "hello",
        "10 +",
        "",
        "10 ** 11",
        "2 + unknown",
        "abs(-5)",
        "10 > 5",
        "'hello'",
    ],
)
def test_invalid_expressions(expression):
    with pytest.raises(ValueError):
        calculate(expression)


# Security tests
def test_python_function_execution_is_rejected():
    with pytest.raises(ValueError):
        calculate("__import__('os').system('echo unsafe')")


def test_attribute_access_is_rejected():
    with pytest.raises(ValueError):
        calculate("10.real")


def test_boolean_values_are_rejected():
    with pytest.raises(ValueError):
        calculate("True")


# Expression length limit
def test_expression_too_long():
    expression = "1" * 101

    with pytest.raises(ValueError, match="Expression is too long"):
        calculate(expression)


# Result size limit
def test_result_too_large():
    with pytest.raises(ValueError, match="Result is too large"):
        calculate("1e100 * 10")
