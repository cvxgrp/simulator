# Quality charter

This file holds the simulator maintainers' own quality decisions, which
`/rhiza:quality` reads before scoring. It changes no gate and no threshold:
`pyproject.toml` and the template's configuration still decide what the tools
enforce.

## Accepted deviations

### Maintainability index of `portfolio.py` and `state.py`

- **Accepted:** `uvx radon mi src -s` rates `src/cvx/simulator/portfolio.py` at
  B (9.2) and `src/cvx/simulator/state.py` at B (14.4), both with radon 6.0.1.
- **Reason:** by default radon counts multi-line strings as code, and much of
  both files is docstrings with runnable examples, which are the API reference.
  With `radon mi -m`, which counts docstrings as comments, both modules are
  rated A: 59.0 and 54.4. Reaching A without that flag would mean moving the
  documentation out.
- **Scope:** this covers the maintainability index of these two modules only, and
  only while `uvx radon mi -m -s` rates both A and `uvx radon cc src -n C` lists
  no block in either.
- **Decided in:** #846, closed by the maintainers, and #878.
