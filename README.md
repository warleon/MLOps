# MLOps

Template for ML projects: Hydra-configured experiments, per-epoch data augmentation
schedules, DVC for data/model versioning against S3-compatible storage, MLflow for
experiment and model tracking, and scripted remote GPU training.

## Layout

```
configs/            Hydra config groups (data, model, augmentation, training, tracking)
src/mlops/
  data/             datasets (synthetic + ImageFolder)
  augmentations/    per-epoch albumentations pipeline builder
  models/           model factory (resnet18, simple_cnn)
  training/         training loop (MLflow experiment + model tracking)
  train.py          entrypoint: python -m mlops.train
  evaluate.py       entrypoint: python -m mlops.evaluate
dvc.yaml            train -> evaluate pipeline
docker-compose.mlflow.yml   self-hosted MLflow tracking server
scripts/            remote GPU start/stop/ssh/sync/train
Makefile            shortcuts for all of the above
```

## One-time setup

1. `cp .env.example .env` and fill in:
   - `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_ENDPOINT_URL` for your
     S3-compatible bucket (AWS S3, MinIO, R2, Wasabi, ...). Leave `AWS_ENDPOINT_URL`
     empty for real AWS S3.
   - `DVC_S3_BUCKET` — the bucket DVC and MLflow both use.
   - `MLFLOW_TRACKING_URI` — where the MLflow server will run (see below).
   - `REMOTE_HOST` / `REMOTE_DIR` / `AWS_PROFILE` / `EC2_INSTANCE_ID` for the GPU box.
2. `dvc remote` is already configured (`.dvc/config`) to use
   `s3://$DVC_S3_BUCKET/data` with the endpoint/credentials above. Edit
   `.dvc/config`'s `url` if your bucket/prefix differs.
3. `make sync` (or `uv sync --extra notebook`) to install dependencies.
4. Start the MLflow tracking server: `make mlflow-up` (runs on whichever machine
   you run it on — laptop, a small VM, or the GPU box itself). Visit
   `http://localhost:5000` (or that machine's address) to see live metric charts,
   params, and the model registry as runs come in.

## Day-to-day operation

**Run an experiment locally:**
```
make train ARGS="training.epochs=30 model=simple_cnn augmentation=none"
```
Any dotted path under `configs/` can be overridden this way (Hydra syntax). Each
run logs params, per-epoch metrics, and the trained model to MLflow as it trains —
that's the single source of truth for metrics and visualization; DVC isn't
involved in that part (see "MLflow vs. DVC" below).

**Run the full pipeline (train + evaluate) with DVC, with caching:**
```
make repro
```
`dvc repro` skips stages whose deps/params haven't changed. Use
`dvc exp run --set-param training.lr=0.01` to queue parameter sweeps as DVC
experiments without touching your configs — each sweep still logs to MLflow
for comparison.

**MLflow vs. DVC — who's responsible for what:**
- **MLflow**: all metrics, params, and the model registry. Open its UI to see
  live training curves and compare runs.
- **DVC**: data versioning (`dvc add`/`push`/`pull`) and pipeline-level caching
  (`dvc.yaml`'s dependency graph, so `dvc repro` skips unchanged stages). It
  also tracks the trained checkpoint as a pipeline `out`, which is a convenience
  for reproducibility (rerun `dvc repro` and get the same file back), not a second
  metrics system — the model itself is also logged to MLflow's registry, which
  is where you'd pull a specific version from for serving.
Metrics only go through MLflow — not DVCLive — to avoid tracking the same
numbers in two systems that would need to stay in sync.

**Versioning data and models:**
- `dvc add data/raw/<dataset>` once you have real data, then commit the `.dvc`
  file git creates.
- `dvc push` / `dvc pull` move the actual bytes to/from S3; git only ever holds
  the small `.dvc` pointer files.
- `dvc.yaml`'s `outs:` already tracks the trained checkpoint as a pipeline output.

**Configuring data augmentation per epoch:**
Edit `configs/augmentation/*.yaml`. Each file is a list of `stages`, each with
an `epoch_start` and a list of `albumentations` transforms (any class in the
`albumentations` namespace, by name + constructor kwargs). The scheduler
(`src/mlops/augmentations/pipeline.py`) swaps the active pipeline at the start
of each epoch — nothing to change in code to try a new schedule, just point
at a different file: `augmentation=none` or add `configs/augmentation/aggressive.yaml`.

**Jupyter (optional):** `make notebook` launches Jupyter Lab with the project's
venv as a kernel, for EDA or one-off plotting. Not needed for training/experiment
runs — those go through `mlops.train`, not notebooks, so results stay reproducible.

## MLflow backend store: sqlite vs. Postgres

The default (`docker compose -f docker-compose.mlflow.yml up -d`) uses sqlite
on a Docker volume — simplest option, fine for one person. MLflow's backend
store is SQLAlchemy-based, so Postgres/MySQL/sqlite/mssql are the only options;
**MongoDB is not supported**, there's no way to point it at a Mongo instance.

For a server more than one person relies on, use Postgres instead — either:
- **Bundled**: `docker compose -f docker-compose.mlflow.yml --profile with-db up -d`
  with `POSTGRES_PASSWORD` set in `.env`, then set
  `MLFLOW_BACKEND_STORE_URI=postgresql://mlflow:<password>@postgres:5432/mlflow`.
- **External/managed** (e.g. a database Dokploy provisions for you): leave the
  `with-db` profile off and set `MLFLOW_BACKEND_STORE_URI` to that database's
  connection string directly.

A sqlite-file-synced-to-S3-on-shutdown approach is technically possible but
not implemented here: it loses anything written since the last sync on a
crash (vs. a clean shutdown), and breaks outright with more than one MLflow
replica writing the same file. Postgres removes both problems for about the
same setup effort once you're running this as an always-on service rather
than disposable local dev.

## Deploying the MLflow server on Dokploy (separate from the GPU box)

The GPU box should stay dedicated to training — it gets stopped/started on
demand and shouldn't be where your experiment history lives. Running the
MLflow server as a standalone Dokploy app on a different, always-on host
keeps tracking data available even while the GPU box is off.

1. Push this repo (or at least `docker-compose.mlflow.yml` and `docker/mlflow/`)
   to a git remote Dokploy can pull from.
2. In Dokploy: create an Application of type **Compose**, point it at the repo
   + branch, and set the compose file path to `docker-compose.mlflow.yml`.
3. Pick a backend store:
   - Use Dokploy's **Databases** tab to provision a Postgres instance, then set
     `MLFLOW_BACKEND_STORE_URI` (in this app's Environment tab) to the internal
     connection string Dokploy gives you — don't enable the `with-db` profile
     in that case, you don't need the bundled Postgres too.
   - Or enable the `with-db` profile for the bundled Postgres and set
     `POSTGRES_PASSWORD` instead.
4. Add every other variable from `.env.example` (`AWS_ACCESS_KEY_ID`,
   `AWS_SECRET_ACCESS_KEY`, `AWS_ENDPOINT_URL`, `AWS_REGION`, `DVC_S3_BUCKET`)
   to the app's Environment Variables.
5. Expose it through Dokploy's **Domains** tab (routes via its built-in Traefik
   proxy, with automatic HTTPS) rather than relying on the raw `5000:5000` port
   mapping — that mapping is for local `docker compose` testing, not for how
   you'd want this reachable from the internet.
6. Deploy. The `mlflow-data` / `mlflow-postgres` named volumes persist across
   redeploys of the same app; they're only lost if you delete the app or the
   volume directly.
7. Update `MLFLOW_TRACKING_URI` in `.env` — on your laptop and on the GPU box
   — to the domain Dokploy gave this app (e.g. `https://mlflow.yourdomain.com`).
   Confirm the GPU box can actually reach it (security group / firewall rules);
   it's no longer `localhost` for either machine.

(Dokploy's exact tab names/flow can shift between versions — the shape above
should hold, but check its dashboard against this if something's moved.)

## Remote GPU training

The GPU box is any EC2 instance reachable over SSH (the `anthony-gpu` alias in
`~/.ssh/config` by default, but every script reads `REMOTE_HOST` from `.env`
so this isn't hardcoded):

```
make gpu-start              # boot the instance (waits until running)
make gpu-status             # check state
make remote-train ARGS="training.epochs=50"   # rsync code, uv sync, train on the GPU
make gpu-ssh                # drop into a shell on the box
make gpu-stop                # stop billing when you're done
```

`remote-train` does not sync data or venvs — run `dvc pull` on the remote (or
let it happen as part of your own remote setup) so the box has the dataset.
Make sure `MLFLOW_TRACKING_URI` in `.env` is an address the GPU box can reach
(not `localhost` unless the server runs on the box itself) so remote runs show
up in the same tracking server as local ones.

`scripts/gpu` requires `uv` installed on the remote host
(`curl -LsSf https://astral.sh/uv/install.sh | sh`) and the AWS CLI + credentials
for `AWS_PROFILE` configured locally (wherever you run `make gpu-start`, not on
the remote box).

## What's still missing for a production-grade setup

This template covers the core loop (configure → augment → train → track →
version → run remotely). Things worth adding as the project matures:

- **CI**: a GitHub Actions / GitLab CI job running `dvc repro` or at least
  linting + a tiny smoke-train on every PR, so broken configs get caught early.
- **Model registry promotion policy**: MLflow's registry can hold multiple
  versions per model name; decide (and script) how a run gets promoted from
  "logged" to "staging" to "production" rather than doing it by hand in the UI.
- **Data validation**: nothing currently checks incoming data for schema drift,
  class imbalance, or corrupt files before training starts — consider
  Great Expectations or a lightweight custom check as a `dvc.yaml` stage before
  `train`.
- **Hyperparameter search**: Hydra supports multirun (`-m`) and has an Optuna
  sweeper plugin (`hydra-optuna-sweeper`) if/when grid search isn't enough.
- **Reproducible environments on the remote box**: `remote_train.sh` assumes
  `uv` + system CUDA drivers are already present; a Dockerfile or AMI baking in
  the CUDA toolkit avoids per-box drift.
- **Artifact lifecycle**: nothing currently prunes old `outputs/`, old MLflow
  runs, or old DVC cache entries — these grow unbounded on both local disks and
  the S3 bucket over time.
- **Secrets management**: `.env` is fine for one person; for a team, move
  `AWS_*` credentials to a proper secrets manager (AWS Secrets Manager, SOPS,
  etc.) rather than passing around `.env` files.
- **Tests**: there's no test suite yet — at minimum, cover the augmentation
  scheduler's stage-selection logic and the model factory, since a silent
  mistake there is easy to miss but corrupts every downstream run.
