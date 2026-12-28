# Contributing to macroeconomic-sim

Contributions are welcome. Discuss substantial scope or methodology changes in an issue before opening a focused pull request.

## Local checks from repository root

```bash
python -m pip install -e '.[dev]'
python -m pytest tests/unit/test_core_model.py -k 'test_model_initialization or test_model_parameters' -q
```

## Pull requests

- Describe motivation, affected interfaces, and checks actually run. The smoke commands are not a numerical certification.
- Keep generated outputs, API keys and private datasets out of commits.
- For numerical changes, provide a reproducible fixture, baseline, units, assumptions and expected tolerance; disclose limitations.
- Update relevant documentation and respect existing code, model-weight, data and third-party licensing terms. Do not assume a license for external resources.
