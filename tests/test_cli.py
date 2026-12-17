import pytest

from ragbench.cli import _positive_int, _probability, main


@pytest.mark.parametrize(("value", "expected"), [("1", 1), ("5", 5)])
def test_positive_int_accepts_positive_integer_strings(value: str, expected: int) -> None:
    assert _positive_int(value) == expected


@pytest.mark.parametrize(("value", "expected"), [("0", 0.0), ("0.75", 0.75), ("1", 1.0)])
def test_probability_accepts_values_in_closed_unit_interval(
    value: str, expected: float
) -> None:
    assert _probability(value) == expected


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["eval", "--k", "0"], "must be a positive integer"),
        (["eval", "--k", "-2"], "must be a positive integer"),
        (["eval", "--k", "1.5"], "must be a positive integer"),
        (["eval", "--fail-below", "nan"], "must be a finite number between 0 and 1"),
        (["eval", "--fail-below", "inf"], "must be a finite number between 0 and 1"),
        (["eval", "--fail-below", "-0.1"], "must be a finite number between 0 and 1"),
        (["eval", "--fail-below", "1.01"], "must be a finite number between 0 and 1"),
    ],
)
def test_cli_rejects_invalid_eval_gate_arguments(args, message: str, capsys) -> None:
    with pytest.raises(SystemExit) as error:
        main(args)

    assert error.value.code == 2
    assert message in capsys.readouterr().err
