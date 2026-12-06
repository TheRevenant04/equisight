# AGENTS.md

## Project Overview

**Equisight** is a financial data analytics and predictive modelling project focused on the Indian equity market (NSE). It investigates whether financially strong, relatively overlooked Indian companies exhibit characteristics that predict stronger future stock returns.

## Documentation

- [README.md](../README.md) — project vision, problem statement, research question, market and scope, technical stack, and pipeline commands.
- [Product Specifications](docs/product_specifications.md) — implementation deliverables: data collection, processing, feature engineering, predictive modelling, trading strategy, simulation, automation, project structure, milestones, acceptance criteria, risks, and final deliverable.
- [Coding Guidelines](docs/coding-guidelines.md) — Python conventions for formatting, imports, type hints, docstrings, naming, error handling, logging, and testing.
- [Git Feature Branching Strategy](docs/git-workflow.md) — branch types, naming conventions, and step-by-step workflow.
- [Commit Guidelines](docs/commit-guidelines.md) — conventional commit format, types, subject line rules, and examples.
- [PR Guidelines](docs/pr-guidelines.md) — pull request process, CI checks, review cycle, merge and cleanup.

## Key Details

- **Version:** v1
- **Market:** Indian equity market (National Stock Exchange of India)
- **Primary language:** Python
- **Universe:** ~20–30 NSE mid-cap and small-cap companies
- **Prediction horizon:** Next 20 trading days (~one trading month)
- **Historical period:** 2015–2025, subject to availability

## Example Pipeline Commands

```
python -m src.data.collect
python -m src.data.prepare
python -m src.features.build
python -m src.models.train
python -m src.models.predict
python -m src.strategy.backtest
```
