"""Core broker data models and abstract interface."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    OPEN = "OPEN"
    FILLED = "FILLED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


@dataclass
class OrderRequest:
    """Request to place a new order."""

    ticker: str
    side: OrderSide
    quantity: int
    order_type: OrderType = OrderType.MARKET
    price: Optional[float] = None
    product: str = "MIS"  # Margin Intraday Squareoff for Indian brokers
    validity: str = "DAY"


@dataclass
class Order:
    """Represents an order in the broker system."""

    order_id: str
    ticker: str
    side: OrderSide
    quantity: int
    order_type: OrderType
    price: Optional[float]
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: int = 0
    average_price: Optional[float] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    message: Optional[str] = None


@dataclass
class Position:
    """Represents an open position."""

    ticker: str
    quantity: int
    average_price: float
    last_price: float
    pnl: float = 0.0
    unrealized_pnl: float = 0.0


@dataclass
class AccountInfo:
    """Account summary information."""

    available_cash: float
    used_margin: float
    total_equity: float


class BaseBroker(ABC):
    """Abstract interface for broker integrations.

    All brokers must implement this interface so the rest of the system can
    interact with them uniformly regardless of the underlying provider.
    """

    @abstractmethod
    def connect(self) -> bool:
        """Establish a connection to the broker.

        Returns:
            True if the connection was established successfully.
        """

    @abstractmethod
    def is_connected(self) -> bool:
        """Return whether the broker is currently connected."""

    @abstractmethod
    def place_order(self, request: OrderRequest) -> Order:
        """Place a new order.

        Args:
            request: The order request to place.

        Returns:
            The placed order with an assigned order id and initial status.
        """

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """Cancel an open order.

        Args:
            order_id: The id of the order to cancel.

        Returns:
            True if the cancellation was successful.
        """

    @abstractmethod
    def get_order(self, order_id: str) -> Optional[Order]:
        """Retrieve the current state of an order.

        Args:
            order_id: The id of the order to retrieve.

        Returns:
            The order if found, otherwise None.
        """

    @abstractmethod
    def get_positions(self) -> list[Position]:
        """Return all open positions."""

    @abstractmethod
    def get_account(self) -> AccountInfo:
        """Return account summary information."""

    @abstractmethod
    def get_quote(self, ticker: str) -> Optional[float]:
        """Return the latest price quote for a ticker.

        Args:
            ticker: The ticker symbol.

        Returns:
            The latest price if available, otherwise None.
        """
