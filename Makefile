.PHONY: sync train evaluate repro mlflow-up mlflow-down notebook \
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

mlflow-up:       ## start the self-hosted MLflow tracking server
	docker compose -f docker-compose.mlflow.yml up -d

mlflow-down:     ## stop the MLflow tracking server
	docker compose -f docker-compose.mlflow.yml down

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
