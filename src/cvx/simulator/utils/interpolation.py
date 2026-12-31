#    Copyright 2023 Stanford University Convex Optimization Group
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
"""Interpolation utilities for time series data.

This module provides functions for interpolating missing values in time series
and validating that time series don't have missing values in the middle.
"""

from typing import cast

import pandas as pd
import polars as pl


def _check_series_type(ts: object) -> None:
    """Raise ``TypeError`` unless ``ts`` is a pandas or polars Series."""
    if not isinstance(ts, pd.Series | pl.Series):
        msg = f"Expected pd.Series or pl.Series, got {type(ts)}"
        raise TypeError(msg)


def _pl_observed(ts: pl.Series) -> pl.Series:
    """Return a mask of the entries in ``ts`` that are neither null nor NaN."""
    if ts.dtype.is_float():
        return ts.is_not_null() & ts.is_not_nan()
    return ts.is_not_null()


def interpolate(ts: pd.Series | pl.Series) -> pd.Series | pl.Series:
    """Interpolate missing values in a time series between the first and last valid indices.

    This function fills forward (ffill) missing values in a time series, but only
    between the first and last valid indices. Values outside this range remain NaN/null.

    Parameters
    ----------
    ts : pd.Series or pl.Series
        The time series to interpolate

    Returns:
    -------
    pd.Series or pl.Series
        The interpolated time series

    Examples:
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> ts = pd.Series([1, np.nan, np.nan, 4, 5])
    >>> interpolate(ts)
    0    1.0
    1    1.0
    2    1.0
    3    4.0
    4    5.0
    dtype: float64

    """
    _check_series_type(ts)

    # If the input is a polars Series, use the polars-specific function
    if isinstance(ts, pl.Series):
        return interpolate_pl(ts)
    first = ts.first_valid_index()
    last = ts.last_valid_index()

    if first is not None and last is not None:
        ts_slice = ts.loc[first:last]
        ts_slice = ts_slice.ffill()
        result = ts.copy()
        result.loc[first:last] = ts_slice
        return result
    return ts


def valid(ts: pd.Series | pl.Series) -> bool:
    """Check if a time series has no missing values between the first and last valid indices.

    This function verifies that a time series doesn't have any NaN/null values in the middle.
    It's acceptable to have NaNs/nulls at the beginning or end of the series.

    Parameters
    ----------
    ts : pd.Series or pl.Series
        The time series to check

    Returns:
    -------
    bool
        True if the time series has no missing values between the first and last valid indices,
        False otherwise

    Examples:
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> ts1 = pd.Series([np.nan, 1, 2, 3, np.nan])  # NaNs only at beginning and end
    >>> valid(ts1)
    True
    >>> ts2 = pd.Series([1, 2, np.nan, 4, 5])  # NaN in the middle
    >>> valid(ts2)
    False

    """
    _check_series_type(ts)

    # If the input is a polars Series, use the polars-specific function
    if isinstance(ts, pl.Series):
        return valid_pl(ts)
    # Check if the series with NaNs dropped has the same indices as the interpolated series with NaNs dropped
    # If they're the same, there are no NaNs in the middle of the series
    interpolated = cast(pd.Series, interpolate(ts))
    return bool(ts.dropna().index.equals(interpolated.dropna().index))


def interpolate_pl(ts: pl.Series) -> pl.Series:
    """Interpolate missing values in a polars time series between the first and last valid indices.

    This function fills forward (ffill) missing values in a time series, but only
    between the first and last valid indices. NaN counts as missing, like null.
    Values outside this range remain unchanged.

    Parameters
    ----------
    ts : pl.Series
        The time series to interpolate

    Returns:
    -------
    pl.Series
        The interpolated time series

    Examples:
    --------
    >>> import polars as pl
    >>> ts = pl.Series([1, None, None, 4, 5])
    >>> interpolate_pl(ts)  # doctest: +NORMALIZE_WHITESPACE
    shape: (5,)
    Series: '' [i64]
    [
        1
        1
        1
        4
        5
    ]

    """
    # Find first and last valid indices
    observed = _pl_observed(ts)
    observed_indices = observed.arg_true()

    if len(observed_indices) == 0:
        return ts

    first = observed_indices[0]
    last = observed_indices[-1]

    # Create a new series with the same length as the original
    values = ts.to_list()

    # Fill forward within the slice between first and last valid indices
    current_value = None
    for i in range(first, last + 1):
        if observed[i]:
            current_value = values[i]
        else:
            values[i] = current_value

    # Create a new series with the filled values
    return pl.Series(values, dtype=ts.dtype)


def valid_pl(ts: pl.Series) -> bool:
    """Check if a polars time series has no missing values between the first and last valid indices.

    This function verifies that a time series doesn't have any null or NaN values in the middle.
    It's acceptable to have them at the beginning or end of the series.

    Parameters
    ----------
    ts : pl.Series
        The time series to check

    Returns:
    -------
    bool
        True if the time series has no missing values between the first and last valid indices,
        False otherwise

    Examples:
    --------
    >>> import polars as pl
    >>> ts1 = pl.Series([None, 1, 2, 3, None])  # Nulls only at beginning and end
    >>> valid_pl(ts1)
    True
    >>> ts2 = pl.Series([1, 2, None, 4, 5])  # Null in the middle
    >>> valid_pl(ts2)
    False

    """
    # Get indices of values that are neither null nor NaN
    observed_indices = _pl_observed(ts).arg_true()

    if len(observed_indices) <= 1:
        return True

    # The series is valid when the observed values form a contiguous run: their
    # count equals the span between the first and last observed index (inclusive).
    first = observed_indices[0]
    last = observed_indices[-1]
    return bool(len(observed_indices) == last - first + 1)


def interpolate_df_pl(df: pl.DataFrame) -> pl.DataFrame:
    """Interpolate missing values in a polars DataFrame between the first and last valid indices for each column.

    This function applies interpolate_pl to each column of a DataFrame,
    filling forward (ffill) missing values in each column, but only
    between the first and last valid indices. NaN counts as missing, like null.
    Values outside this range remain unchanged.

    Parameters
    ----------
    df : pl.DataFrame
        The DataFrame to interpolate

    Returns:
    -------
    pl.DataFrame
        The interpolated DataFrame

    Examples:
    --------
    >>> import polars as pl
    >>> df = pl.DataFrame({
    ...     'A': [1.0, None, None, 4.0, 5.0],
    ...     'B': [None, 2.0, None, 4.0, None]
    ... })
    >>> interpolate_df_pl(df)
    shape: (5, 2)
    ┌─────┬──────┐
    │ A   ┆ B    │
    │ --- ┆ ---  │
    │ f64 ┆ f64  │
    ╞═════╪══════╡
    │ 1.0 ┆ null │
    │ 1.0 ┆ 2.0  │
    │ 1.0 ┆ 2.0  │
    │ 4.0 ┆ 4.0  │
    │ 5.0 ┆ null │
    └─────┴──────┘

    """
    # Apply interpolate_pl to each column
    result = {}
    for col in df.columns:
        result[col] = interpolate_pl(df[col])

    return pl.DataFrame(result)


def valid_df_pl(df: pl.DataFrame) -> bool:
    """Check if a polars DataFrame has no missing values between the first and last valid indices for each column.

    This function verifies that each column in the DataFrame doesn't have any null or NaN values in the middle.
    It's acceptable to have them at the beginning or end of each column.

    Parameters
    ----------
    df : pl.DataFrame
        The DataFrame to check

    Returns:
    -------
    bool
        True if all columns in the DataFrame have no missing values between their first and last valid indices,
        False otherwise

    Examples:
    --------
    >>> import polars as pl
    >>> df1 = pl.DataFrame({
    ...     'A': [None, 1, 2, 3, None],  # Nulls only at beginning and end
    ...     'B': [None, 2, 3, 4, None]   # Nulls only at beginning and end
    ... })
    >>> valid_df_pl(df1)
    True
    >>> df2 = pl.DataFrame({
    ...     'A': [1, 2, None, 4, 5],     # Null in the middle
    ...     'B': [1, 2, 3, 4, 5]         # No nulls
    ... })
    >>> valid_df_pl(df2)
    False

    """
    # Check each column
    return all(valid_pl(df[col]) for col in df.columns)


def reject_interior_gaps(prices: pd.DataFrame) -> None:
    """Raise if a price series has missing values between its first and last valid price.

    Parameters
    ----------
    prices : pd.DataFrame
        The prices to check, with one column per asset

    Raises:
    ------
    ValueError
        If any column has such a gap. The message names all of them

    Examples:
    --------
    >>> import pandas as pd
    >>> reject_interior_gaps(pd.DataFrame({"A": [None, 1.0, 2.0], "B": [1.0, 2.0, None]}))

    """
    gaps = [str(name) for name, series in prices.items() if not valid(series)]
    if gaps:
        msg = (
            f"`prices` has missing values between the first and last valid price of: {', '.join(gaps)}. "
            "Fill them first, e.g. with `prices.apply(cvx.simulator.interpolate)`."
        )
        raise ValueError(msg)


def reject_zero_or_infinite(prices: pd.DataFrame) -> None:
    """Raise if a price is zero or infinite, as no position can be derived from it.

    Parameters
    ----------
    prices : pd.DataFrame
        The prices to check, with one column per asset

    Raises:
    ------
    ValueError
        If any column has such a price. The message names all of them

    Examples:
    --------
    >>> import pandas as pd
    >>> reject_zero_or_infinite(pd.DataFrame({"A": [1.0, 0.0], "B": [1.0, 2.0]}))
    Traceback (most recent call last):
        ...
    ValueError: `prices` has zero or infinite values in: A.

    """
    bad = [str(name) for name, series in prices.items() if series.isin([0.0, float("inf"), float("-inf")]).any()]
    if bad:
        msg = f"`prices` has zero or infinite values in: {', '.join(bad)}."
        raise ValueError(msg)
