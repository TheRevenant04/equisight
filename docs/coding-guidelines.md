# Coding Guidelines

This document defines coding conventions for the Equisight project. All Python code should follow these guidelines.

## Language

- Primary language: Python (3.13+)
- Follow [PEP 8](https://peps.python.org/pep-0008/) style conventions.
- Use [PEP 484](https://peps.python.org/pep-0484/) type hints for all function signatures and public APIs.

## Formatting

- Indent with 4 spaces (no tabs).
- Maximum line length: 100 characters.
- Use double quotes for strings unless the string contains double quotes.
- One blank line between top-level functions and classes; two blank lines between class methods is not required—use one.
- Trailing commas in multi-line collections and function calls.

## Imports

Order imports in the following groups, separated by a blank line:

1. Standard library imports.
2. Third-party imports.
3. Local application imports.

Within each group, sort alphabetically. Use absolute imports.

```python
import os
import sys
from typing import List, Optional

import pandas as pd
import numpy as np
import yfinance as yf

from src.data.collect import download_prices
from src.features.build import compute_returns
```

Avoid wildcard imports (`from module import *`).

## Type Hints

- Annotate all function parameters and return types.
- Use `Optional`, `List`, `Dict`, `Tuple` from `typing` where needed (or built-in `list`, `dict`, `tuple` on Python 3.13+).
- Avoid `Any` unless necessary; document why.

```python
def compute_returns(prices: list[float]) -> list[float]:
    ...
```

## Docstrings

- Use Google-style docstrings for all public functions, classes, and methods.
- Document parameters, return values, and raised exceptions.

```python
def compute_returns(prices: list[float]) -> list[float]:
    """Calculate daily percentage returns from a price series.

    Args:
        prices: List of closing prices in chronological order.

    Returns:
        List of daily returns.

    Raises:
        ValueError: If prices contains fewer than two elements.
    """
```

## Naming Conventions

| Item              | Convention      | Example              |
|-------------------|-----------------|----------------------|
| Modules           | `snake_case`    | `data_collect.py`    |
| Packages          | `snake_case`    | `src/data/`          |
| Classes           | `PascalCase`    | `PriceCollector`     |
| Functions         | `snake_case`    | `compute_returns()`  |
| Variables         | `snake_case`    | `daily_returns`      |
| Constants         | `UPPER_SNAKE`   | `MAX_RETRIES`        |
| Private members   | `_snake_case`   | `_cache`             |

## Error Handling

- Prefer specific exceptions over bare `except`.
- Do not swallow exceptions silently; log or re-raise with context.
- Validate inputs at function boundaries.

```python
try:
    data = yf.download(ticker)
except Exception as exc:
    raise RuntimeError(f"Failed to download data for {ticker}") from exc
```

## Logging

- Use the standard `logging` module instead of `print`.
- Use module-level loggers: `logger = logging.getLogger(__name__)`.
- Log at appropriate levels (`debug`, `info`, `warning`, `error`).

## Testing

- Place tests under `tests/`, mirroring the `src/` structure.
- Name test files `test_<module>.py` and test functions `test_<scenario>()`.
- Use `pytest` as the test runner.
- Write deterministic tests; avoid hardcoding dates or external API calls—use mocks or fixtures.

## Data Handling

- Store raw data separately from processed data (`data/raw/`, `data/processed/`).
- Use Parquet for processed datasets; CSV for raw imports where appropriate.
- Never use future information when constructing historical features (avoid look-ahead bias).
- Align fundamental data with its actual publication date.

## Project Structure

Follow the repository structure defined in [Product Specifications](product_specifications.md:534):

```text
src/
  data/collect.py
  data/prepare.py
  features/build.py
  models/train.py
  models/predict.py
  strategy/backtest.py
tests/
dashboard/app.py
```

## Linting and Type Checking

Run the following before committing:

- Linter (e.g., `ruff` or `flake8`).
- Type checker (e.g., `mypy`).
- Formatter (e.g., `black` or `ruff format`).

Ensure the repository is in a working state after each change.
