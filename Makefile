.PHONY: install lint format test cov run docker hooks clean

PYTHON := python3
PIP    := $(PYTHON) -m pip

install:        ## Installe le projet + outils de dev
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"

hooks:          ## Active les hooks pre-commit
	pre-commit install

lint:           ## Vérifie le style (ruff)
	ruff check .
	ruff format --check .

format:         ## Reformate le code (ruff)
	ruff check --fix .
	ruff format .

test:           ## Lance les tests
	pytest

cov:            ## Tests + couverture
	pytest --cov --cov-report=term-missing

run:            ## Démarre le serveur VoIP
	uvicorn callme.voip.server:app --host 0.0.0.0 --port 8080

docker:         ## Build l'image Docker
	docker build -t callme:latest .

clean:          ## Nettoie les caches
	rm -rf .ruff_cache .pytest_cache .coverage coverage.xml htmlcov
	find . -name __pycache__ -type d -exec rm -rf {} +
