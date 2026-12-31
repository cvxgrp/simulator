"""Tests for the validation checks in the Portfolio class.

This module contains tests for the validation checks in the Portfolio class's
__post_init__ method, specifically testing error conditions for non-monotonic
and non-unique indices, as well as mismatches between prices and units.
"""

import pandas as pd
import pytest

from cvx.simulator import Portfolio


def test_non_unique_prices_index():
    """Test that Portfolio raises an error for non-unique prices index.

    This test verifies that the Portfolio correctly raises a ValueError when
    initialized with a prices DataFrame that has duplicate index values.
    """
    # Create DataFrames with duplicate index in prices
    dates1 = pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-02"])
    dates2 = pd.DatetimeIndex(["2020-01-01", "2020-01-02"])
    prices = pd.DataFrame(index=dates1, data={"A": [1, 2, 3]})
    units = pd.DataFrame(index=dates2, data={"A": [10, 20]})

    # Verify that initializing a Portfolio with these DataFrames raises a ValueError
    with pytest.raises(ValueError, match="`prices` index must be unique"):
        Portfolio(prices=prices, units=units, aum=1000)


def test_non_monotonic_units_index():
    """Test that Portfolio raises an error for non-monotonic units index.

    This test verifies that the Portfolio correctly raises a ValueError when
    initialized with a units DataFrame that has a non-monotonically increasing index.
    """
    # Create DataFrames with non-monotonic index in units
    dates1 = pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-03"])
    dates2 = pd.DatetimeIndex(["2020-01-01", "2020-01-03", "2020-01-02"])
    prices = pd.DataFrame(index=dates1, data={"A": [1, 2, 3]})
    units = pd.DataFrame(index=dates2, data={"A": [10, 20, 30]})

    # Verify that initializing a Portfolio with these DataFrames raises a ValueError
    with pytest.raises(ValueError, match="`units` index must be monotonic increasing"):
        Portfolio(prices=prices, units=units, aum=1000)


def test_non_unique_units_index():
    """Test that Portfolio raises an error for non-unique units index.

    This test verifies that the Portfolio correctly raises a ValueError when
    initialized with a units DataFrame that has duplicate index values.
    """
    # Create DataFrames with duplicate index in units
    dates1 = pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-03"])
    dates2 = pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-02"])
    prices = pd.DataFrame(index=dates1, data={"A": [1, 2, 3]})
    units = pd.DataFrame(index=dates2, data={"A": [10, 20, 30]})

    # Verify that initializing a Portfolio with these DataFrames raises a ValueError
    with pytest.raises(ValueError, match="`units` index must be unique"):
        Portfolio(prices=prices, units=units, aum=1000)


def test_units_index_not_in_prices():
    """Test that Portfolio raises an error when units index contains dates not in prices.

    This test verifies that the Portfolio correctly raises a ValueError when
    initialized with a units DataFrame that has index values not present in the prices DataFrame.
    """
    # Create DataFrames with units index containing dates not in prices
    dates1 = pd.DatetimeIndex(["2020-01-01", "2020-01-02"])
    dates2 = pd.DatetimeIndex(["2020-01-01", "2020-01-03"])
    prices = pd.DataFrame(index=dates1, data={"A": [1, 2]})
    units = pd.DataFrame(index=dates2, data={"A": [10, 30]})

    # Verify that initializing a Portfolio with these DataFrames raises a ValueError
    with pytest.raises(ValueError, match="`units` index contains dates not present in `prices`"):
        Portfolio(prices=prices, units=units, aum=1000)


def test_units_assets_not_in_prices():
    """Test that Portfolio raises an error when units contains assets not in prices.

    This test verifies that the Portfolio correctly raises a ValueError when
    initialized with a units DataFrame that has columns not present in the prices DataFrame.
    """
    # Create DataFrames with units containing assets not in prices
    dates = pd.DatetimeIndex(["2020-01-01", "2020-01-02"])
    prices = pd.DataFrame(index=dates, data={"A": [1, 2]})
    units = pd.DataFrame(index=dates, data={"A": [10, 20], "B": [30, 40]})

    # Verify that initializing a Portfolio with these DataFrames raises a ValueError
    with pytest.raises(ValueError, match="`units` contains assets not present in `prices`"):
        Portfolio(prices=prices, units=units, aum=1000)


@pytest.mark.parametrize("change", [lambda s: s.iloc[:2], lambda s: s.shift(400, freq="D"), lambda s: s.iloc[::-1]])
def test_aum_index_differs_from_prices(change):
    """Test that Portfolio rejects an aum series that is too short, shifted or in another order."""
    dates = pd.date_range("2020-01-01", periods=3)
    prices = pd.DataFrame(index=dates, data={"A": [1.0, 2.0, 4.0]})
    aum = pd.Series([100.0, 101.0, 103.0], index=dates)

    with pytest.raises(ValueError, match="`aum` index must be the same as the `prices` index"):
        Portfolio(prices=prices, units=prices * 0 + 1, aum=change(aum))

    portfolio = Portfolio(prices=prices, units=prices * 0 + 1, aum=aum)
    assert portfolio.weights["A"].tolist() == pytest.approx([1 / 100, 2 / 101, 4 / 103])


def test_interior_gaps():
    """Test that Portfolio rejects missing prices inside a series, but not at its ends."""
    dates = pd.date_range("2020-01-01", periods=4)
    prices = pd.DataFrame(index=dates, data={"A": [100.0, 110.0, None, 130.0], "B": [None, 10.0, 10.0, None]})
    units = pd.DataFrame(1.0, index=dates, columns=["A", "B"])

    with pytest.raises(ValueError, match=r"valid price of: A\. Fill them first"):
        Portfolio(prices=prices, units=units, aum=1000)

    portfolio = Portfolio(prices=prices.assign(A=[100.0, 110.0, 120.0, 130.0]), units=units, aum=1000)
    assert portfolio.nav.iloc[-1] == pytest.approx(1030.0)


def test_zero_and_infinite_prices():
    """Test that Portfolio names every column with a zero or infinite price, and accepts negative ones."""
    dates = pd.date_range("2020-01-01", periods=2)
    prices = pd.DataFrame(
        index=dates,
        data={"A": [1.0, 0.0], "B": [1.0, 2.0], "C": [float("inf"), 1.0], "D": [1.0, -float("inf")], "E": [-1.0, 1.0]},
    )
    units = pd.DataFrame(1.0, index=dates, columns=prices.columns)

    with pytest.raises(ValueError, match=r"zero or infinite values in: A, C, D\."):
        Portfolio(prices=prices, units=units, aum=1000)

    portfolio = Portfolio(prices=prices[["B", "E"]], units=units[["B", "E"]], aum=1000)
    assert portfolio.nav.iloc[-1] == pytest.approx(1003.0)
