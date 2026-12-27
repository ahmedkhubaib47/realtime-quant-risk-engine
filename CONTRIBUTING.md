# Contributing

Issues and pull requests are welcome.

## Development setup

```bash
pip install -r requirements.txt
python -m pytest tests -q
python scripts/run_all.py
```

## Ground rules

- **Synthetic data only.** Do not add market, employer, client, or
  other third-party data to this repository. New experiments should
  generate seeded synthetic data inside the package and label it as
  such.
- **Numbers must be reproducible.** Any result quoted in the README
  must come from `scripts/run_all.py` output (`results/summary.json`)
  at the stated seed. If you change a model, regenerate the results
  and update the README in the same pull request.
- **Tests for new estimators.** Streaming estimators should be checked
  against a batch equivalent or an analytic case, following the
  existing test style.
- **No look-ahead.** Backtests must score forecasts committed before
  the realized value is absorbed, and hyperparameter selection must
  use training data only.
- American spelling in code, comments, and documentation.
