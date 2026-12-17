# Examples

Each script exercises one feature of the template end to end, against the
synthetic dataset so nothing needs real data or cloud credentials unless
noted. Run them from the repo root (they `cd` there themselves) or directly:
`./examples/01_quickstart_train.sh`.

| Script | Demonstrates |
|---|---|
| `01_quickstart_train.sh` | A single training run with Hydra CLI overrides, logged to MLflow. |
| `02_augmentation_schedules.sh` | Per-epoch augmentation config groups (`augmentation=none\|default\|aggressive`) — same model/data, three runs, compare train/val curves in MLflow. |
| `03_hydra_multirun_sweep.sh` | Hydra's `-m` multirun: every combination of `model=resnet18,simple_cnn` × `training.lr=0.001,0.01`, each its own MLflow run. |
| `04_make_toy_dataset.py` | Generates a tiny on-disk dataset at `data/raw/toy_images/` for the `ImageFolderDataset` path (as opposed to the synthetic in-memory one every other example uses). |
| `05_dvc_data_versioning.sh` | `dvc add` on that dataset — what gets committed to git (a small `.dvc` pointer) vs. what DVC pushes to S3. Runs `dvc push` too if `.env` has real S3 credentials, otherwise explains what it would do. |
| `06_dvc_pipeline.sh` | The committed `dvc.yaml` pipeline (`train` → `evaluate`) via `dvc repro`, run twice to show stage-level caching (second run skips both stages). Takes a few minutes on CPU with default settings. |
| `07_dvc_experiments_sweep.sh` | `dvc exp run --queue` / `--run-all` for a param grid — unlike a bare `dvc exp run`, this never checks the swept values into your working tree. |
| `08_mlflow_model_registry.py` | Picks the best run in an experiment by a metric, registers it in the MLflow model registry, and promotes it via alias (MLflow's current replacement for the old Staging/Production stages). Run a training example first. |
| `09_remote_gpu_training.sh` | Reference commands for training on the remote GPU box (`scripts/gpu`, `scripts/remote_train.sh`) — prints the commands rather than running them, since they need real infra configured. |
| `notebook_quickstart.ipynb` | Querying and plotting MLflow run history from a notebook, via the optional `notebook` dependency group. |

## Before running anything

`make sync` (or `uv sync --extra notebook`) once, as usual. Most scripts set
`training.device=cpu` and small sample counts explicitly so they finish in
seconds on a laptop — nothing here needs the GPU box or a real S3 bucket
except where noted (05, 09).

To see what any of these logged, start the MLflow UI first:
```
make mlflow-up
open http://localhost:5000
```
