# Changelog

## v0.1.0 — 2026-12-27

Initial release.

- Seeded synthetic tick simulator (geometric Brownian motion, jumps,
  U-shaped intraday seasonality, volatility-dependent spread) and
  10-level order-book snapshot generation.
- Microstructure measures: microprice, depth-weighted mid, order-book
  imbalance, walk-the-book slippage, effective spread, Kyle lambda.
- O(1) online estimators: Welford mean/variance, incremental
  VWAP/TWAP, EWMA volatility, realized and bipower variation with jump
  decomposition.
- Local-linear-trend Kalman filter dynamic hedge ratio with
  innovation-likelihood process-noise selection, benchmarked against
  rolling OLS on a known drifting-beta simulation.
- Intraday 99% VaR/ES engine (parametric and filtered historical
  simulation) with out-of-sample exceedance scoring and Kupiec
  proportion-of-failures backtest.
- Almgren–Chriss optimal execution: closed-form trajectory,
  SLSQP cross-validation, efficient frontier, and simulated
  implementation shortfall versus TWAP/VWAP under common random
  numbers.
- End-to-end per-tick latency and throughput benchmark.
- One-command reproduction (`scripts/run_all.py`) writing
  `results/summary.json`, CSV tables, and figures; 45-test pytest
  suite.
