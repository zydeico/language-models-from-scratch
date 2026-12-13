.PHONY: install test train eval serve
install:
	python3 -m pip install -e .
test:
	python3 -m pytest tests -q
train:
	python3 examples/quickstart.py
eval:
	python3 scripts/evaluate.py --help
serve:
	python3 -m lmfs.serve --help
