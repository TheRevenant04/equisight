"""In-memory paper-trading broker for simulation and testing.

No network calls are made. Orders are accepted and filled immediately at
the last known quote. Useful for validating order-routing logic without
risking capital or depending on a live broker API.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from .base import (
    AccountInfo,
    BaseBroker,
    Order,
    OrderRequest,
    OrderSide,
    OrderStatus,
    Position,
)

logger = logging.getLogger(__name__)


class PaperBroker(BaseBroker):
    """Paper-trading broker that simulates order execution in memory."""

    def __init__(self, initial_cash: float = 100000.0) -> None:
        self.initial_cash = float(initial_cash)
        self.cash = float(initial_cash)
        self._orders: dict[str, Order] = {}
        self._positions: dict[str, Position] = {}
        self._quotes: dict[str, float] = {}
        self._order_counter = 0
        self._connected = False

    def connect(self) -> bool:
        self._connected = True
        logger.info("Paper broker connected (cash=%.2f)", self.cash)
        return True

    def is_connected(self) -> bool:
        return self._connected

    def place_order(self, request: OrderRequest) -> Order:
        if not self._connected:
            raise RuntimeError("Broker is not connected")
        price = request.price or self._quotes.get(request.ticker)
        if price is None:
            raise ValueError(f"No price available for {request.ticker}")

        cost = price * request.quantity
        if request.side == OrderSide.BUY and cost > self.cash:
            order_id = f"PAPER-{self._next_id()}"
            order = Order(
                order_id=order_id,
                ticker=request.ticker,
                side=request.side,
                quantity=request.quantity,
                order_type=request.order_type,
                price=price,
                status=OrderStatus.REJECTED,
                message="Insufficient cash",
            )
            self._orders[order_id] = order
            return order

        self._order_counter += 1
        order_id = f"PAPER-{self._order_counter}"
        order = Order(
            order_id=order_id,
            ticker=request.ticker,
            side=request.side,
            quantity=request.quantity,
            order_type=request.order_type,
            price=price,
            status=OrderStatus.FILLED,
            filled_quantity=request.quantity,
            average_price=price,
        )
        self._orders[order_id] = order

        if request.side == OrderSide.BUY:
            self.cash -= cost
            existing = self._positions.get(request.ticker)
            if existing is None:
                self._positions[request.ticker] = Position(
                    ticker=request.ticker,
                    quantity=request.quantity,
                    average_price=price,
                    last_price=price,
                )
            else:
                total_qty = existing.quantity + request.quantity
                existing.average_price = (
                    existing.average_price * existing.quantity + price * request.quantity
                ) / total_qty
                existing.quantity = total_qty
                existing.last_price = price
        else:
            self.cash += cost
            existing = self._positions.get(request.ticker)
            if existing is not None:
                existing.quantity -= request.quantity
                if existing.quantity <= 0:
                    del self._positions[request.ticker]
        return order

    def cancel_order(self, order_id: str) -> bool:
        order = self._orders.get(order_id)
        if order is None or order.status in (
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
        ):
            return False
        order.status = OrderStatus.CANCELLED
        order.updated_at = datetime.utcnow()
        return True

    def get_order(self, order_id: str) -> Optional[Order]:
        return self._orders.get(order_id)

    def get_positions(self) -> list[Position]:
        positions = []
        for ticker, pos in self._positions.items():
            pos.last_price = self._quotes.get(ticker, pos.last_price)
            pos.unrealized_pnl = (pos.last_price - pos.average_price) * pos.quantity
            positions.append(pos)
        return positions

    def get_account(self) -> AccountInfo:
        positions_value = sum(p.last_price * p.quantity for p in self._positions.values())
        return AccountInfo(
            available_cash=self.cash,
            used_margin=0.0,
            total_equity=self.cash + positions_value,
        )

    def get_quote(self, ticker: str) -> Optional[float]:
        return self._quotes.get(ticker)

    def set_quote(self, ticker: str, price: float) -> None:
        """Update the quote for a ticker (test helper)."""
        self._quotes[ticker] = float(price)

    def _next_id(self) -> int:
        self._order_counter += 1
        return self._order_counter
