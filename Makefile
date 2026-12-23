.PHONY: eda eda-offline test lint

eda:
	python scripts/download_data.py
	python scripts/run_eda.py --offline

eda-offline:
	python scripts/download_data.py --offline
	python scripts/run_eda.py --offline

test:
	python -m pytest -q

lint:
	python -m ruff check .
	python -m ruff format --check .

.PHONY: model model-offline

model:
	python scripts/model_train.py --online --verify-repeat

model-offline:
	python scripts/model_train.py --offline --verify-repeat

.PHONY: serve-demo serve-historical

serve-demo:
	python scripts/serve.py --mode demo

serve-historical:
	python scripts/serve.py --mode historical

.PHONY: load-test

load-test:
	python scripts/load_test.py --mode demo

.PHONY: verify-demo verify-historical load-historical stress-historical

verify-demo:
	python scripts/verify_release.py --mode demo

verify-historical:
	python scripts/verify_release.py --mode historical

load-historical:
	python scripts/load_test.py --mode historical

stress-historical:
	python scripts/load_test.py --mode historical --stress
