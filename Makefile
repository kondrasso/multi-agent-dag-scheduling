.PHONY: all daggen mlvp test smoke smoke-training preflight clean distclean

SMOKE_DIR ?= $(CURDIR)/.smoke

all: daggen mlvp

daggen:
	$(MAKE) -C daggen

mlvp:
	$(MAKE) -C cpp/mlvp all

test: mlvp
	uv run python -m unittest discover -s tests
	$(MAKE) -C cpp/mlvp test

smoke: daggen test
	./cpp/mlvp/build/bin/mlvp_benchmark --generate 2 --n 20 --workspace 1 \
		--assign-types alpha --policies mlvp,donf,fifo,minmin,maxmin

smoke-training:
	mkdir -p $(SMOKE_DIR)
	uv run python -m dag_scheduling.evaluation.generate_data --smoke --data_dir $(SMOKE_DIR)/data
	uv run python -m dag_scheduling.evaluation.train_all --alg both --ws 1 --n 3 \
		--gens 1 --pop 2 --data_dir $(SMOKE_DIR)/data --out_dir $(SMOKE_DIR)/models
	uv run python -m dag_scheduling.evaluation.benchmark --ws 1 --n 3 \
		--data-dir $(SMOKE_DIR)/data --nn_dir $(SMOKE_DIR)/models --mcts_dir $(SMOKE_DIR)/models \
		--records-dir $(SMOKE_DIR)/shared-eval
	uv run python -m dag_scheduling.algorithms.marl.train --ws 1 --n 3 \
		--corpus $(SMOKE_DIR)/data/train_marl_ws1_n3.pkl \
		--iters 1 --out $(SMOKE_DIR)/marl_smoke --gpus 0 --log_every 1
	uv run python -m dag_scheduling.evaluation.benchmark --ws 1 --n 3 \
		--data-dir $(SMOKE_DIR)/data --family marl --marl-checkpoint $(SMOKE_DIR)/marl_smoke \
		--records-dir $(SMOKE_DIR)/marl-eval

preflight:
	./scripts/preflight.sh

clean:
	find . \( -path ./.git -o -path ./.venv -o -path ./daggen/.git \) -prune -o -type d -name __pycache__ -exec rm -rf {} +
	find . \( -path ./.git -o -path ./.venv -o -path ./daggen/.git \) -prune -o -type f \( -name '*.pyc' -o -name '*.pyo' \) -exec rm -f {} +
	rm -rf .pytest_cache .ruff_cache .mypy_cache .uv-cache build dist
	$(MAKE) -C cpp/mlvp clean
	rm -f daggen/*.o

distclean: clean
	rm -rf results cpp/mlvp/runs .smoke
	rm -f daggen/daggen gurobi.log
