# Smets–Wouters DSGE model (Python research implementation)

An independent Python implementation inspired by Smets and Wouters (2007), organized around model configuration, steady-state and solution methods, estimation, diagnostics, forecasting and optional extensions. This repository is experimental research software; it is not an official model release or verified replication of the paper's exact results.

## Install and try it

```bash
git clone https://github.com/gustavorubim/macroeconomic-sim.git
cd macroeconomic-sim
python -m venv .venv
source .venv/bin/activate # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
python -m pytest tests/unit/test_core_model.py -k "test_model_initialization or test_model_parameters"
```

For a documented solver/IRF example from the repository root:

```bash
PYTHONPATH=. MPLBACKEND=Agg python examples/simple_example_final_fix.py
```

Inspect `config/` and [the usage guide](docs/USAGE_GUIDE.md) before estimation or forecasting. Model outputs depend on assumptions, parameter choices, solver and data. A local import or unit test does not validate an empirical forecast.

## Repository guide

| Area | Location |
|---|---|
| Implementation | [dsge/](dsge/) |
| Config and examples | [config/](config/), [examples/](examples/) |
| Estimation and forecast entry points | [run_estimation.py](run_estimation.py), [run_forecast.py](run_forecast.py) |
| Usage and architecture | [usage guide](docs/USAGE_GUIDE.md), [technical reference](docs/README-reference.md) |
| Tests | [tests/](tests/) |

## Verification and contributing

The [offline smoke workflow](.github/workflows/ci.yml) checks Python imports/compilation and the two existing model construction/parameter tests. It is intentionally bounded and does not claim the complete historical test suite or solver parity passes. For additional test commands, see the [technical reference](docs/README-reference.md).

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## License and citation

No standalone LICENSE is present. An earlier README referred to MIT, but the applicable terms and copyright provenance need maintainer confirmation before reuse. This documentation update does not establish or change licensing rights. Cite this repository and the original paper:

Smets, F. & Wouters, R. (2007), “Shocks and Frictions in US Business Cycles: A Bayesian DSGE Approach,” *American Economic Review*, 97(3), 586–606.
