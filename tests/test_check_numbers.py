"""The comparison of printed reproduction numbers with their references."""

import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "reproductions" / "check_numbers.py"
spec = importlib.util.spec_from_file_location("check_numbers", PATH)
check_numbers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_numbers)

REF = "12 draws\n  mean    1.01  21.81\n  bound 1.68e-07\n"


def test_without_a_tolerance_only_the_same_text_passes():
    assert check_numbers.same(REF, REF)
    assert not check_numbers.same(REF.replace("1.01", "1.02"), REF)


@pytest.mark.parametrize(
    "old, new, ok",
    [
        ("1.01", "1.02", True),  # last digit
        ("21.81", "22.10", True),  # 1.3 %
        ("21.81", "22.60", False),  # 3.6 %
        ("1.01", "1.04", False),
        (" 21.81", "21.81", True),  # width of a column
        ("12 draws", "13 draws", False),  # whole numbers are exact
        ("mean", "median", False),
        ("1.01  21.81", "1.01", False),  # a number is missing
        ("  21.81", " -21.81", False),  # a sign
        ("1.68e-07", "1.80e-07", False),  # no absolute slack for tiny numbers
        ("1.68e-07", "5.9e-13", False),
    ],
)
def test_tolerance_on_decimal_numbers(old, new, ok):
    assert check_numbers.same(REF.replace(old, new), REF, (0.015, 0.02)) is ok


def test_percentages_have_their_own_slack():
    ref = "share 52.1%  size 1.00\n"
    assert check_numbers.same("share 54.0%  size 1.00\n", ref, (0.01, 0.0, 3.0))
    assert not check_numbers.same("share 56.0%  size 1.00\n", ref, (0.01, 0.0, 3.0))
    assert not check_numbers.same("share 52.1%  size 1.10\n", ref, (0.01, 0.0, 3.0))
    assert not check_numbers.same("share 52.4%  size 1.00\n", ref, (0.01, 0.0))
    # a share of 0 or 100 % is a statement of its own
    for old, new in (("0.0%", "0.1%"), ("100.0%", "99.9%"), ("4.4%", "5.4%")):
        assert not check_numbers.same(new, old, (0.01, 0.0, 3.0))


def test_every_tolerance_belongs_to_a_check():
    assert set(check_numbers.TOLERANCE) <= set(check_numbers.CHECKS)
