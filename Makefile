.PHONY: sync train evaluate repro mlflow-up mlflow-down mlflow-status notebook \
        gpu-start gpu-stop gpu-status gpu-ssh remote-sync remote-train dvc-pull dvc-push

sync:            ## install/update the local environment
	uv sync --extra notebook

train:           ## run a local training job; pass ARGS="training.epochs=5 ..." for overrides
	uv run python -m mlops.train $(ARGS)

evaluate:        ## evaluate the last checkpoint
	uv run python -m mlops.evaluate $(ARGS)

repro:           ## run the full dvc.yaml pipeline (train + evaluate), caching unchanged stages
	uv run dvc repro

dvc-pull:        ## pull data/model artifacts from the S3 remote
	uv run dvc pull

dvc-push:        ## push data/model artifacts to the S3 remote
	uv run dvc push

mlflow-up:       ## start the MLflow tracking server in the background (logs: .mlflow/server.log)
	mkdir -p .mlflow
	setsid nohup ./scripts/mlflow_server.sh > .mlflow/server.log 2>&1 < /dev/null & echo $$! > .mlflow/server.pid
	@sleep 1 && echo "started (PID $$(cat .mlflow/server.pid)) — http://localhost:5000"

mlflow-down:     ## stop the MLflow tracking server (escalates to SIGKILL if it won't shut down gracefully)
	@if [ -f .mlflow/server.pid ] && kill -0 "$$(cat .mlflow/server.pid)" 2>/dev/null; then \
		pgid="$$(cat .mlflow/server.pid)"; \
		kill -- -"$$pgid" 2>/dev/null; \
		for i in 1 2 3 4 5; do \
			kill -0 "$$pgid" 2>/dev/null || break; \
			sleep 1; \
		done; \
		if kill -0 "$$pgid" 2>/dev/null; then \
			echo "didn't exit after SIGTERM, sending SIGKILL"; \
			kill -9 -- -"$$pgid" 2>/dev/null; \
		fi; \
		rm -f .mlflow/server.pid; \
		echo "stopped"; \
	else \
		rm -f .mlflow/server.pid; \
		echo "not running"; \
	fi

mlflow-status:   ## check whether the MLflow tracking server process is alive and responding
	@if [ -f .mlflow/server.pid ] && kill -0 "$$(cat .mlflow/server.pid)" 2>/dev/null; then \
		echo "process: running (PID $$(cat .mlflow/server.pid))"; \
	else \
		echo "process: not running"; \
	fi
	@code=$$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://localhost:5000 2>/dev/null || echo 000); \
	if [ "$$code" = "200" ]; then \
		echo "http://localhost:5000: reachable"; \
	else \
		echo "http://localhost:5000: not reachable (status $$code)"; \
	fi

notebook:        ## launch Jupyter Lab (optional dependency group)
	uv run --extra notebook jupyter lab

gpu-start:       ## start the remote GPU instance
	./scripts/gpu start

gpu-stop:        ## stop the remote GPU instance
	./scripts/gpu stop

gpu-status:      ## check remote GPU instance state
	./scripts/gpu status

gpu-ssh:         ## ssh into the remote GPU instance
	./scripts/gpu ssh

remote-sync:     ## rsync local code to the remote GPU instance
	./scripts/remote_sync.sh

remote-train:    ## sync + train on the remote GPU instance; pass ARGS="..." for Hydra overrides
	./scripts/remote_train.sh $(ARGS)
