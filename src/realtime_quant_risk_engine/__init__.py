"""Real-time quantitative risk engine on seeded synthetic market data."""

__version__ = "0.1.0"

from . import benchmark, execution, kalman, microstructure, online_stats, risk, simulator

__all__ = [
    "benchmark",
    "execution",
    "kalman",
    "microstructure",
    "online_stats",
    "risk",
    "simulator",
    "__version__",
]
