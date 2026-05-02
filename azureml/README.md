# Azure ML — Deploying the VAE Trainer

This folder contains everything needed to run the paper-faithful VAE on Azure
Machine Learning. Nothing in the core codebase needs to change — the training
script already accepts `--data_dir` and `--out_dir` overrides that match
Azure ML's convention of mounting datasets and uploading outputs at runtime.

---

## Prerequisites

1. An Azure ML workspace (`<WS>`), resource group (`<RG>`), and a GPU compute
   cluster (e.g. an `STANDARD_NC6s_v3` named `gpu-cluster`).
2. The Azure CLI with the ML extension:
   ```bash
   az extension add -n ml
   az login
   az configure --defaults workspace=<WS> group=<RG>
   ```

---

## One-time setup

### Step 1 — Register the conda environment

```bash
az ml environment create --file azureml/environment.yml
```

This builds and registers `vae-paper-env` against your workspace. The job
YAML refers to it as `azureml:vae-paper-env@latest`.

### Step 2 — Register MNIST as a data asset

The simplest path is to upload the cached `./data/MNIST` directory you
already have locally:

```bash
az ml data create \
  --name mnist_data \
  --version 1 \
  --type uri_folder \
  --path ./data
```

Azure ML uploads the folder to the default blob store and registers it as
the named asset `mnist_data:1`, which `job_train.yml` references.

---

## Submitting a training job

```bash
az ml job create --file azureml/job_train.yml
```

Azure ML will:

1. Provision (or reuse) the GPU node.
2. Pull the registered environment.
3. Mount `mnist_data` at a local path inside the node and substitute that
   path into `--data_dir`.
4. Create a writable `outputs/run_dir` folder and substitute that into
   `--out_dir`.
5. Run `python -m scripts.train --config configs/mnist.yaml ...`.
6. On completion, upload everything in `outputs/run_dir` (the checkpoints,
   `metrics.csv`, `train.log`) to the workspace blob store.

Stream logs while the job runs:

```bash
az ml job stream -n <job_name>
```

---

## Compatibility notes (validation results for this codebase)

Every check below has been verified against the current code state.

| Concern | Status | Details |
|---|---|---|
| **Linux paths** | ✅ Fixed | `configs/smoke.yaml` no longer hard-codes `/tmp/...`; uses `./runs/smoke` and `./data` |
| **CLI input override** | ✅ Added | `scripts/train.py --data_dir` accepts an external path; falls back to env var `AZUREML_DATA_DIR`; finally to YAML default |
| **CLI output override** | ✅ Already present | `scripts/train.py --out_dir` was already implemented |
| **MLflow auto-logging** | ✅ Compatible | `vae/tracking.py` reads `MLFLOW_TRACKING_URI` from env; Azure ML sets this automatically when MLflow is installed |
| **CUDA detection** | ✅ Works | `vae/utils.py:get_device()` returns CUDA if available; Azure ML GPU SKUs expose `cuda` automatically |
| **Determinism / seeding** | ✅ Works | `set_global_seed()` covers Python/NumPy/Torch/CUDA seeds |
| **No GPU-specific code** | ✅ Works | The model uses standard `nn.Linear` layers and `.to(device)` — runs unmodified on CPU or GPU |
| **Dataset download at runtime** | ⚠ Avoid | TorchVision's MNIST `download=True` will work but slows job start; recommendation is to register MNIST as a data asset (Step 2 above) |
| **Outputs > 5 GB** | ⚠ Watch | Azure ML uploads the entire `outputs/` folder. Keep `ckpt_every` modest; the paper-faithful run produces ~3 MB of checkpoints, so this is fine |

---

## Common operations

**Run the smoke config (1 epoch, tiny model):**
```bash
az ml job create --file azureml/job_train.yml --set command="python -m scripts.train --config configs/smoke.yaml --data_dir \${{inputs.training_data}} --out_dir \${{outputs.run_dir}}"
```

**Run on Frey Face instead:**
Update the data asset to contain `frey_rawface.mat` and change `--config` to
`configs/frey.yaml`.

**Hyperparameter sweep:**
Use Azure ML's `sweep` job type pointing at this `command` job and vary
`--latent_dim` / `--lr` over a search space.

---

## Troubleshooting

- **"`python` not found"** when running locally in Docker → the Dockerfile has
  been patched to symlink `python`, `python3`, and `python3.11` in the runtime
  stage. Rebuild with `docker compose --profile gpu build train-gpu`.

- **"Dataset path not found"** in Azure ML → check the `inputs.training_data`
  asset version exists in the workspace: `az ml data show -n mnist_data --version 1`.

- **Job fails with CUDA OOM** → reduce `batch_size` in `configs/mnist.yaml` or
  pick a larger GPU SKU. The paper uses M=100 which fits comfortably on
  16 GB GPUs.

- **MLflow autologging not appearing** → ensure `mlflow` is in the
  environment (it is, via `azureml/environment.yml`) and check the Azure ML
  studio Job Outputs tab.
