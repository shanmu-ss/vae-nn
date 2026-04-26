.PHONY: help install lint type test smoke train-mnist train-frey eval-mnist clean docker

help:
	@echo "VAE paper-faithful — common commands"
	@echo ""
	@echo "  make install      Install Python dependencies"
	@echo "  make lint         Run ruff"
	@echo "  make type         Run mypy"
	@echo "  make test         Run pytest"
	@echo "  make smoke        Run a 1-epoch smoke training (CPU OK)"
	@echo "  make train-mnist  Train MNIST (Bernoulli decoder)"
	@echo "  make train-frey   Train Frey Face (Gaussian decoder)"
	@echo "  make eval-mnist   Evaluate MNIST checkpoint + manifold"
	@echo "  make docker       Build Docker image"
	@echo "  make clean        Remove runs/, mlruns/, __pycache__/"

install:
	pip install -r requirements.txt
	pip install ruff mypy pytest pytest-cov mlflow

lint:
	ruff check vae scripts tests

type:
	mypy vae --ignore-missing-imports --no-strict-optional

test:
	pytest tests/ -v

smoke:
	python -m scripts.train --config configs/mnist.yaml

train-mnist:
	python -m scripts.train --config configs/mnist.yaml --mlflow

train-frey:
	python -m scripts.train --config configs/frey.yaml --mlflow

eval-mnist:
	python -m scripts.eval --config configs/mnist.yaml --ckpt runs/mnist/best.pt

docker:
	docker build -t vae-paper:cpu .

clean:
	rm -rf runs mlruns
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .mypy_cache -exec rm -rf {} +
	find . -type d -name .ruff_cache -exec rm -rf {} +
