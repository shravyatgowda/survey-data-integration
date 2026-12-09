.PHONY: install data run test clean

install:
	pip install -r requirements.txt

data:
	PYTHONPATH=src python -m survey_integration.generate_data

run:
	PYTHONPATH=src python -m survey_integration.pipeline

test:
	python -m pytest -q
