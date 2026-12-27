"""Order-book and trade-cost microstructure measures."""

from __future__ import annotations

import numpy as np

from .simulator import OrderBookSnapshot


def microprice(book: OrderBookSnapshot) -> float:
    """Size-weighted mid price (Stoikov-style top-of-book microprice)."""
    bid_size, ask_size = book.bid_sizes[0], book.ask_sizes[0]
    return float((book.best_ask * bid_size + book.best_bid * ask_size)
                 / (bid_size + ask_size))


def order_book_imbalance(book: OrderBookSnapshot, levels: int | None = None) -> float:
    """(bid depth - ask depth) / (bid depth + ask depth), in [-1, 1]."""
    n = levels or len(book.bid_sizes)
    bid_depth = float(book.bid_sizes[:n].sum())
    ask_depth = float(book.ask_sizes[:n].sum())
    return (bid_depth - ask_depth) / (bid_depth + ask_depth)


def depth_weighted_mid(book: OrderBookSnapshot, levels: int | None = None) -> float:
    """Mid of the size-weighted average bid and ask prices over depth."""
    n = levels or len(book.bid_sizes)
    bid_vwap = float(np.average(book.bid_prices[:n], weights=book.bid_sizes[:n]))
    ask_vwap = float(np.average(book.ask_prices[:n], weights=book.ask_sizes[:n]))
    return 0.5 * (bid_vwap + ask_vwap)


def walk_the_book(book: OrderBookSnapshot, side: str, quantity: float) -> dict:
    """Cost of a market order that walks the book.

    Returns the volume-weighted execution price, filled quantity, and
    slippage versus the mid price in basis points. Raises if the book
    does not carry enough displayed depth.
    """
    if side not in ("buy", "sell"):
        raise ValueError("side must be 'buy' or 'sell'")
    prices = book.ask_prices if side == "buy" else book.bid_prices
    sizes = book.ask_sizes if side == "buy" else book.bid_sizes
    if quantity <= 0:
        raise ValueError("quantity must be positive")
    if quantity > sizes.sum():
        raise ValueError("insufficient displayed depth for quantity")
    remaining, notional = float(quantity), 0.0
    for price, size in zip(prices, sizes):
        take = min(remaining, float(size))
        notional += take * float(price)
        remaining -= take
        if remaining <= 0:
            break
    vwap = notional / quantity
    sign = 1.0 if side == "buy" else -1.0
    return {"vwap": vwap, "filled": float(quantity),
            "slippage_bps": sign * 1e4 * (vwap - book.mid) / book.mid}


def effective_spread_bps(trade_price: float, mid: float, side: str) -> float:
    """Effective spread: twice the signed distance from the mid, in bps."""
    sign = 1.0 if side == "buy" else -1.0
    return float(2.0 * sign * 1e4 * (trade_price - mid) / mid)


def kyle_lambda(price_changes: np.ndarray, signed_volume: np.ndarray) -> float:
    """Kyle (1985) price-impact coefficient from an OLS regression of
    price changes on signed order flow."""
    x = np.asarray(signed_volume, dtype=float)
    y = np.asarray(price_changes, dtype=float)
    if x.shape != y.shape or x.size < 2:
        raise ValueError("inputs must be equal-length arrays with >= 2 points")
    x_dm = x - x.mean()
    return float(x_dm @ (y - y.mean()) / (x_dm @ x_dm))
