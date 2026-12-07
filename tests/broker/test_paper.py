"""Tests for the broker paper-trading module."""

from __future__ import annotations

import pytest

from src.broker import OrderRequest, OrderSide, OrderType, PaperBroker


@pytest.fixture
def broker() -> PaperBroker:
    b = PaperBroker(initial_cash=100000.0)
    b.connect()
    b.set_quote("TITAN.NS", 100.0)
    return b


def test_paper_broker_connects(broker: PaperBroker) -> None:
    assert broker.is_connected()


def test_paper_broker_buy_order(broker: PaperBroker) -> None:
    order = broker.place_order(
        OrderRequest(
            ticker="TITAN.NS",
            side=OrderSide.BUY,
            quantity=10,
            order_type=OrderType.MARKET,
        )
    )
    assert order.status is not None
    account = broker.get_account()
    assert account.available_cash == 100000.0 - 100.0 * 10
    positions = broker.get_positions()
    assert len(positions) == 1
    assert positions[0].ticker == "TITAN.NS"
    assert positions[0].quantity == 10


def test_paper_broker_sell_order(broker: PaperBroker) -> None:
    broker.place_order(
        OrderRequest(
            ticker="TITAN.NS",
            side=OrderSide.BUY,
            quantity=10,
            order_type=OrderType.MARKET,
        )
    )
    b2 = PaperBroker(initial_cash=100000.0)
    b2.connect()
    b2.set_quote("TITAN.NS", 100.0)
    b2.place_order(
        OrderRequest(
            ticker="TITAN.NS",
            side=OrderSide.BUY,
            quantity=10,
            order_type=OrderType.MARKET,
        )
    )
    sell = b2.place_order(
        OrderRequest(
            ticker="TITAN.NS",
            side=OrderSide.SELL,
            quantity=4,
            order_type=OrderType.MARKET,
        )
    )
    assert sell.status is not None
    positions = b2.get_positions()
    assert positions[0].quantity == 6
    account = b2.get_account()
    assert account.available_cash == 100000.0 - 100.0 * 6


def test_paper_broker_insufficient_cash(broker: PaperBroker) -> None:
    # Try to buy more than cash allows at current quote
    order = broker.place_order(
        OrderRequest(
            ticker="TITAN.NS",
            side=OrderSide.BUY,
            quantity=1000000,
            order_type=OrderType.MARKET,
        )
    )
    assert order.status.name == "REJECTED"
