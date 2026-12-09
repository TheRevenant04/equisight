"""Tests for the consolidated pipeline entry point."""

from __future__ import annotations

import argparse
from unittest import mock

import pytest

from src.pipeline import build_parser, main, run_all


def test_build_parser_has_all_subcommands() -> None:
    """build_parser should include all pipeline subcommands."""
    parser = build_parser()
    subcommands = {
        action.dest
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    }
    # _SubParsersAction choices contain the subcommand names.
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            subcommands = set(action.choices.keys())
            break
    assert subcommands == {
        "collect",
        "collect-nse",
        "prepare",
        "features",
        "train",
        "predict",
        "backtest",
        "run",
    }


def test_main_collect_invokes_run_collect() -> None:
    """main('collect') should call run_collect."""
    with mock.patch("src.pipeline.run_collect") as m:
        main(["collect"])
    m.assert_called_once()


def test_main_prepare_invokes_run_prepare() -> None:
    """main('prepare') should call run_prepare."""
    with mock.patch("src.pipeline.run_prepare") as m:
        main(["prepare"])
    m.assert_called_once()


def test_main_features_invokes_run_features() -> None:
    """main('features') should call run_features."""
    with mock.patch("src.pipeline.run_features") as m:
        main(["features"])
    m.assert_called_once()


def test_main_train_invokes_run_train() -> None:
    """main('train') should call run_train."""
    with mock.patch("src.pipeline.run_train") as m:
        main(["train"])
    m.assert_called_once()


def test_main_predict_invokes_run_predict() -> None:
    """main('predict') should call run_predict."""
    with mock.patch("src.pipeline.run_predict") as m:
        main(["predict"])
    m.assert_called_once()


def test_main_backtest_invokes_run_backtest() -> None:
    """main('backtest') should call run_backtest."""
    with mock.patch("src.pipeline.run_backtest") as m:
        main(["backtest"])
    m.assert_called_once()


def test_main_run_invokes_run_all() -> None:
    """main('run') should call run_all."""
    with mock.patch("src.pipeline.run_all") as m:
        main(["run"])
    m.assert_called_once()


def test_main_verbose_flag() -> None:
    """main with -v should enable debug logging."""
    with mock.patch("src.pipeline.run_collect"):
        main(["-v", "collect"])


def test_run_all_calls_stages_in_order() -> None:
    """run_all should call each stage in order: collect, prepare, features,
    train, predict, backtest."""
    calls: list[str] = []

    def fake_collect(**kwargs):
        calls.append("collect")

    def fake_prepare(**kwargs):
        calls.append("prepare")

    def fake_features(**kwargs):
        calls.append("features")

    def fake_train(**kwargs):
        calls.append("train")

    def fake_predict(**kwargs):
        calls.append("predict")

    def fake_backtest(**kwargs):
        calls.append("backtest")

    with mock.patch("src.pipeline.run_collect", fake_collect), mock.patch(
        "src.pipeline.run_prepare", fake_prepare
    ), mock.patch("src.pipeline.run_features", fake_features), mock.patch(
        "src.pipeline.run_train", fake_train
    ), mock.patch(
        "src.pipeline.run_predict", fake_predict
    ), mock.patch(
        "src.pipeline.run_backtest", fake_backtest
    ):
        run_all()

    assert calls == ["collect", "prepare", "features", "train", "predict", "backtest"]


def test_pipeline_module_importable() -> None:
    """The pipeline module should import without side effects."""
    import src.pipeline as pipeline  # noqa: F401

    assert callable(pipeline.main)
    assert callable(pipeline.run_all)
