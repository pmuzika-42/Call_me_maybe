install:
	uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

clean:
	find . -type d -name ".venv" -prune -o \
		-type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .mypy_cache data/output

lint:
	flake8 src/
	mypy src/ --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	flake8 src/
	mypy src/ --strict

.PHONY: run install debug clean lint lint-strict
