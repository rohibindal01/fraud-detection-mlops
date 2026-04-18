# Contributing

Thank you for your interest in contributing!

## Setup

```bash
git clone https://github.com/yourusername/fraud-detection-mlops
cd fraud-detection-mlops
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Branch Strategy

- `main` — production-ready code only
- `develop` — integration branch
- `feat/<name>` — feature branches

## Running Tests

```bash
pytest tests/ -v --cov=src
```

## Code Style

- Formatter: `black src/ tests/`
- Linter: `ruff check src/ tests/`
- Type hints required on all public functions

## Pull Request Checklist

- [ ] Tests pass (`pytest`)
- [ ] No linting errors (`ruff`)
- [ ] Type hints added
- [ ] Docstring added/updated
- [ ] README updated if behaviour changed
