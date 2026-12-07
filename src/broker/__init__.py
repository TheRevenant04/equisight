"""Broker API integration layer for Equisight.

Provides an abstract broker interface plus a paper-trading implementation for
backtesting/order simulation. A live-broker skeleton (Zerodha Kite Connect) is
included for future integration. The project does not place actual trades or
connect to a brokerage account by default; paper mode is used for simulation.
"""

from __future__ import annotations

from .base import (
    AccountInfo,
    BaseBroker,
    Order,
    OrderRequest,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
)
from .paper import PaperBroker

try:  # pragma: no cover - optional dependency
    from .zerodha import ZerodhaKiteBroker
except ImportError:  # pragma: no cover - optional dependency
    ZerodhaKiteBroker = None

__all__ = [
    "AccountInfo",
    "BaseBroker",
    "Order",
    "OrderRequest",
    "OrderSide",
    "OrderStatus",
    "OrderType",
    "PaperBroker",
    "Position",
    "ZerodhaKiteBroker",
]
