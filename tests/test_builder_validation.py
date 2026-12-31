"""Tests for the validation checks in the Builder class.

This module contains tests for the validation checks in the Builder class's
__post_init__ method, specifically testing error conditions for non-monotonic
and non-unique indices, and for missing prices inside a series.
"""

import pandas as pd
import pytest

from cvx.simulator import Builder, interpolate


def test_non_monotonic_index():
    """Test that Builder raises an error for non-monotonic index.

    This test verifies that the Builder correctly raises a ValueError when
    initialized with a prices DataFrame that has a non-monotonically increasing index.
    """
    # Create a DataFrame with a non-monotonic index
    dates = pd.DatetimeIndex(["2020-01-01", "2020-01-03", "2020-01-02"])
    prices = pd.DataFrame(index=dates, data={"A": [1, 2, 3]})

    # Verify that initializing a Builder with this DataFrame raises a ValueError
    with pytest.raises(ValueError, match="`prices` index must be monotonic increasing"):
        Builder(prices=prices)


def test_non_unique_index():
    """Test that Builder raises an error for non-unique index.

    This test verifies that the Builder correctly raises a ValueError when
    initialized with a prices DataFrame that has duplicate index values.
    """
    # Create a DataFrame with duplicate index values
    dates = pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-02"])
    prices = pd.DataFrame(index=dates, data={"A": [1, 2, 3]})

    # Verify that initializing a Builder with this DataFrame raises a ValueError
    with pytest.raises(ValueError, match="`prices` index must be unique"):
        Builder(prices=prices)


def test_interior_gaps():
    """Test that Builder rejects missing prices inside a series, but not at its ends.

    The error names only the columns with interior gaps, and filling them with
    interpolate, as the message suggests, makes the prices acceptable.
    """
    dates = pd.date_range("2020-01-01", periods=4)
    prices = pd.DataFrame(
        index=dates,
        data={"A": [1.0, None, 3.0, 4.0], "B": [None, 2.0, 3.0, None], "C": [1.0, None, None, 4.0]},
    )

    with pytest.raises(ValueError, match=r"valid price of: A, C\. Fill them first"):
        Builder(prices=prices)

    assert Builder(prices=prices.apply(interpolate)).valid.all()


def test_zero_and_infinite_prices():
    """Test that Builder names every column with a zero or infinite price, and accepts negative ones."""
    dates = pd.date_range("2020-01-01", periods=2)
    prices = pd.DataFrame(
        index=dates,
        data={"A": [1.0, 0.0], "B": [1.0, 2.0], "C": [float("inf"), 1.0], "D": [1.0, -float("inf")], "E": [-1.0, 1.0]},
    )

    with pytest.raises(ValueError, match=r"zero or infinite values in: A, C, D\."):
        Builder(prices=prices)

    assert Builder(prices=prices[["B", "E"]]).valid.all()
