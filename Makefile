.PHONY: install test train eval serve serve-chat docker-build docker-run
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
serve-chat:
	uvicorn server.app:app --host 127.0.0.1 --port 8000
docker-build:
	docker build -f server/Dockerfile -t lmfs-chat .
docker-run:
	docker run --rm -p 127.0.0.1:8000:8000 -v "$(CURDIR)/checkpoints:/models:ro" lmfs-chat
