# 🔄 [cvxsimulator](https://www.cvxgrp.org/simulator)

[![PyPI version](https://badge.fury.io/py/cvxsimulator.svg)](https://badge.fury.io/py/cvxsimulator)
[![Apache 2.0 License](https://img.shields.io/badge/License-APACHEv2-brightgreen.svg)](https://github.com/cvxgrp/simulator/blob/main/LICENSE)
[![Downloads](https://static.pepy.tech/personalized-badge/cvxsimulator?period=month&units=international_system&left_color=black&right_color=orange&left_text=PyPI%20downloads%20per%20month)](https://pepy.tech/project/cvxsimulator)
[![Coverage](https://www.cvxgrp.org/simulator/coverage-badge.svg)](https://www.cvxgrp.org/simulator/reports/html-coverage/)
[![Renovate enabled](https://img.shields.io/badge/renovate-enabled-brightgreen.svg)](https://github.com/renovatebot/renovate)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/cvxgrp/simulator)

A simple yet powerful simulator for investment strategies and portfolio backtesting.

Given a universe of $m$ assets we are given prices for each of them at
time $t_1, t_2, \ldots t_n$, e.g. we operate using an $n \times m$ matrix where
each column corresponds to a particular asset.

In a backtest we iterate in time (e.g. row by row) through the matrix and
allocate positions to all or some of the assets. This tool helps to
simplify the accounting. It keeps track of the available cash,
the profits achieved, etc.

![Analytics](https://raw.githubusercontent.com/cvxgrp/simulator/main/newplot.png)

## 📥 Installation

Install cvxsimulator via pip:

```bash
pip install cvxsimulator
```

## 📊 Creating Portfolios

The simulator is completely agnostic to the trading policy/strategy.
Our approach follows a rather common pattern:

- [Create the builder object](#create-the-builder-object)
- [Loop through time](#loop-through-time)
- [Build the portfolio](#build-the-portfolio)

We demonstrate these steps with simple example policies.
They are never good strategies, but are always valid ones.

### Create the builder object

The user defines a builder object by loading prices
and initializing the amount of cash used in an experiment:

```python
import pandas as pd
from cvx.simulator import Builder

# For doctest, we'll create a small DataFrame instead of reading from a file
dates = pd.date_range("2020-01-01", periods=5)
prices = pd.DataFrame(
    {
        "A": [100, 102, 104, 103, 105],
        "B": [50, 51, 52, 51, 53],
        "C": [200, 202, 198, 205, 210],
        "D": [75, 76, 77, 78, 79],
    },
    index=dates,
)
b = Builder(prices=prices, initial_aum=1e6)
```


Prices have to be valid, there may be NaNs only at the beginning and the end of
each column in the frame.
There can be no NaNs hiding in the middle of any time series.

There is no built-in model for trading costs. To include them, subtract them
from `state.aum` when you set the builder's `aum` in the loop.
The builder helps to fill up the frame of positions. Only once done
we construct the actual portfolio.

### Loop through time

We have overloaded the `__iter__` method to create a custom loop. In each step you set
the holdings through the builder's `position`, `cashposition` or `weights` property.
Let's start with a first strategy. Each day we buy the first asset
(say 0.1 of the portfolio wealth) and short the second by the same amount.

```python
import numpy as np

for t, state in b:
    # buy the first asset, short the second
    pair = ["A", "B"]
    # compute the pair
    units = pd.Series(index=state.assets, data=0.0)
    units[pair] = [state.nav, -state.nav] / state.prices[pair].values
    # update the position
    b.position = 0.1 * units
    # Do not apply trading costs
    b.aum = state.aum

# Check the final positions
print(b.units.iloc[-1].round(2).to_string())
```

```result
A     951.41
B   -1884.87
C       0.00
D       0.00
```


Here t is the growing list of timestamps, e.g. in the first iteration
t is $t1$, in the second iteration it will be $t1, t2$ etc.

A lot of magic is hidden in the state variable.
The state gives access to the currently available cash, the current prices
and the current valuation of all holdings.

Here's a slightly more realistic loop. Given a set of $4$ assets we want to
implement the popular $1/n$ strategy.

```python
b2 = Builder(prices=prices, initial_aum=1e6)

for t, state in b2:
    # each day we invest a quarter of the capital in the assets
    b2.position = 0.25 * state.nav / state.prices
    b2.aum = state.aum

# Check the final positions
print(b2.units.iloc[-1].round(2).to_string())
```

```result
A    2508.94
B    4970.54
C    1254.47
D    3334.67
```



Note that we update the position at the last element in the t list
using a series of actual units rather than weights or cashpositions.
The builder class also exposes setters for such alternative conventions.

```python
b3 = Builder(prices=prices, initial_aum=1e6)

for t, state in b3:
    # each day we invest a quarter of the capital in the assets
    b3.weights = np.ones(4) * 0.25
    b3.aum = state.aum

# Check the final positions
print(b3.units.iloc[-1].round(2).to_string())
```

```result
A    2508.94
B    4970.54
C    1254.47
D    3334.67
```


### Build the portfolio

Once finished it is possible to build the portfolio object:

```python
b3 = Builder(prices=prices, initial_aum=1e6)

for t, state in b3:
    b3.weights = np.ones(4) * 0.25
    b3.aum = state.aum

# Build the portfolio from one of our builders
portfolio = b3.build()
# Verify the portfolio was created successfully
print(type(portfolio).__name__)
```

```result
Portfolio
```


## 📈 Analytics

The portfolio object supports further analysis and exposes
a number of properties, e.g.:

```python
b3 = Builder(prices=prices, initial_aum=1e6)

for t, state in b3:
    b3.weights = np.ones(4) * 0.25
    b3.aum = state.aum

portfolio = b3.build()
print(portfolio.nav.round(2).to_string())
```

```result
2020-01-01    1000000.00
2020-01-02    1015833.33
2020-01-03    1024105.16
2020-01-04    1029096.24
2020-01-05    1053754.39
Freq: D
```

It is possible to generate a snapshot of the portfolio:

```python
b3 = Builder(prices=prices, initial_aum=1e6)
for t, state in b3:
    b3.weights = np.ones(4) * 0.25
    b3.aum = state.aum
portfolio = b3.build()

# Generate a snapshot (returns a plotly figure)
fig = portfolio.snapshot()
print(type(fig).__name__)
```

```result
Figure
```


## 🛠️ Development

### UV Package Manager

Start with:

```bash
make install
```

This will install [uv](https://github.com/astral-sh/uv) and create
the virtual environment defined in
pyproject.toml and locked in uv.lock.

### Marimo Notebooks

We install [marimo](https://marimo.io) on the fly within the aforementioned
virtual environment. Execute:

```bash
make marimo
```

This will install and start marimo for interactive notebook development.

## 📚 Documentation

- Full documentation is available at [cvxgrp.org/simulator](https://www.cvxgrp.org/simulator)
- API reference can be found in the documentation
- Example notebooks are included in the repository under the `book` directory

## 🤝 Contributing

Contributions are welcome! Here's how you can contribute:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Commit your changes: `git commit -m 'Add some feature'`
4. Push to the branch: `git push origin feature-name`
5. Open a pull request

Please make sure to update tests as appropriate and follow the
code style of the project.

## 📄 License

This project is licensed under the Apache License 2.0 - see
the [LICENSE](LICENSE) file for details.

Copyright 2023 Stanford University Convex Optimization Group
