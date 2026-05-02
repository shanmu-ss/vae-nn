# Chapter 01 — Setup: Zero to Running Code

By the end of this chapter you will have a working Python environment, the codebase installed, and the unit tests passing. Plan: about 20–30 minutes if you have nothing yet, 5 minutes if you already use conda.

---

## 1.1 What we are building

Before we install anything, here is the contract:

- You will run `python -m scripts.train --config configs/mnist.yaml` and a Variational Auto-Encoder will train on MNIST.
- It will produce a checkpoint, a metrics CSV, training samples, and a final test-ELBO number.
- You will be able to look at the produced images and say "those look like handwritten digits — the model invented them."

Everything else in this guide is explaining *why* that works.

---

## 1.2 Hardware — what do you need?

| You have… | What to expect |
|---|---|
| A laptop with no GPU | Training works on CPU. ~15 s/epoch on a modern laptop. A 5-epoch demo takes ~75 s. The paper-faithful 100-epoch run takes ~30 minutes. |
| An NVIDIA GPU | CUDA acceleration kicks in automatically. ~1–3 s/epoch. Full run in ~5 min. |
| A Mac with Apple Silicon | PyTorch's MPS backend works but is not auto-detected by this code. CPU is fine for small Nz. |

You do **not** need a server, a cluster, or a paid cloud account. MNIST is small (~12 MB).

---

## 1.3 Step 1: Install Miniconda (if you don't have it)

We use conda because it makes Python + native libraries (CUDA, BLAS, MKL) painless.

### Windows
1. Download the Miniconda installer for Windows from <https://docs.conda.io/en/latest/miniconda.html>.
2. Run the `.exe`, accept defaults. Tick "Add Miniconda to PATH" if asked (optional but convenient).
3. Open a new terminal — PowerShell or `cmd`.

### macOS / Linux
```bash
curl -L https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-x86_64.sh -o miniconda.sh
bash miniconda.sh -b -p $HOME/miniconda3
source $HOME/miniconda3/bin/activate
```

### Verify
```bash
conda --version
# conda 23.x.x  (or similar)
```

---

## 1.4 Step 2: Create a clean environment

We isolate the project's dependencies in their own conda environment so it cannot conflict with anything else on your machine.

```bash
conda create -n ml python=3.11 -y
conda activate ml
```

You should now see `(ml)` at the start of your shell prompt. Every command from here on assumes the env is activated.

---

## 1.5 Step 3: Get the codebase

If you already have it locally (you do — this is a guide *inside* the repo), skip the clone. Otherwise:

```bash
git clone https://github.com/<you>/vae-nn.git
cd vae-nn
```

Look around:

```bash
ls
# CLAUDE.md  Dockerfile  Makefile  README.md  configs  docker-compose.yml
# guide  presentation  pyproject.toml  requirements.txt  scripts  tests  vae
```

---

## 1.6 Step 4: Install Python dependencies

The repo lists everything in `requirements.txt`:

```text
torch>=2.0
torchvision>=0.15
numpy>=1.24
pyyaml>=6.0
matplotlib>=3.7
scipy>=1.10
tensorboard>=2.13
tqdm>=4.65
```

Install with pip (inside the activated `ml` env):

```bash
pip install -r requirements.txt
```

This will pull in PyTorch (the deep learning framework), TorchVision (the dataset utilities), NumPy/SciPy (numerical computing), Matplotlib (plotting), and a few logging libs.

### What if you have an NVIDIA GPU?
If `torch.cuda.is_available()` returns `False` after the install but you have a GPU, install PyTorch with the matching CUDA build. The official picker is at <https://pytorch.org/get-started/locally/>. Example (CUDA 12.1):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Verify the install
```bash
python -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
# torch 2.2.2 cuda? True   <-- (or False if CPU only — that's fine)
```

---

## 1.7 Step 5: Run the unit tests

Two tests verify the math is right *before* you ever train. If either fails, do not proceed — something is wrong with your install.

```bash
pytest tests/ -v
```

Expected output:

```
tests/test_kl.py::test_analytical_kl_matches_mc PASSED
tests/test_reparam.py::test_reparam_grads PASSED

============================== 2 passed in 3.88s ==============================
```

What these tests check:

- **`test_kl.py`** — the analytical KL formula in `losses.py` agrees (within 2%) with a brute-force Monte Carlo estimate using 4096 samples. If wrong, the loss is wrong.
- **`test_reparam.py`** — gradients flow through `z = μ + σ·ε` into the encoder. If wrong, the encoder never trains.

These are tiny tests but they catch the two most common ways a VAE silently produces garbage.

---

## 1.8 Step 6: Run the smoke test (1 epoch, tiny model)

The `smoke.yaml` config is built to fit in under a minute and verify the full pipeline (data load → model → training → checkpoint → eval) end-to-end.

```bash
python -m scripts.train --config configs/smoke.yaml
```

Expected (abbreviated) output:

```
[INFO] smoke: Device: cuda                 ← or 'cpu', either works
[INFO] smoke: Data: train=54000 val=6000 test=10000 batch=64
[INFO] smoke: Trainable parameters: 51,416
[INFO] smoke: Starting training: 1 epochs, 843 steps/epoch
[INFO] smoke: epoch 1 step 100  loss=219.7  ELBO=-219.7  KL=4.9  recon=-214.8
...
[INFO] smoke: epoch 1/train  ELBO=-208.1  KL=4.3  recon=-203.8  (14.4s)
[INFO] smoke: epoch 1/val    ELBO=-200.7
[INFO] smoke: Saved checkpoint: /tmp/runs/smoke/best.pt
[INFO] smoke: TEST ELBO=-200.4  KL=3.4  recon=-197.0
```

Things to notice:

1. The first time you run this, MNIST is downloaded (~12 MB). Subsequent runs are cached.
2. ELBO of −200 is *bad* — but we only ran 1 epoch on a tiny model. We are checking that the pipeline works, not the quality.
3. Two checkpoints (`best.pt`, `last.pt`) and a `metrics.csv` get written to `out_dir`.

---

## 1.9 Step 7: Run the paper-faithful MNIST training

This is the real thing — 100 epochs, 500 hidden units, latent_dim=20. Takes ~30 min on CPU, ~5 min on GPU.

```bash
python -m scripts.train --config configs/mnist.yaml
```

Watch the test ELBO climb from ~−200 in epoch 1 to roughly **−110 to −90 nats** by the end. The original paper reports about −110 nats — anything in that neighborhood means you're reproducing the result.

---

## 1.10 Step 8: Evaluate and inspect

Once training finishes, point the eval script at the best checkpoint:

```bash
python -m scripts.eval --config configs/mnist.yaml --ckpt runs/mnist/best.pt
```

This produces:

- A printed final test ELBO.
- A grid of generated digit samples saved as `samples.png`.
- (If you set `latent_dim: 2` in the config) the famous **manifold plot** from Figure 4 of the paper — a smooth grid of digits showing how the latent space is organised.

---

## 1.11 Common installation problems

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: torch` | Env not activated | `conda activate ml` |
| `RuntimeError: CUDA out of memory` | GPU too small for batch=100 | Reduce `batch_size` to 32 in YAML |
| MNIST download 404 | yann.lecun.com flaky | TorchVision auto-falls back to AWS mirror |
| Frey download fails | NYU mirror down | Skip Frey for now; MNIST works |
| `RuntimeError: No CUDA GPUs available` after `cuda?: True` | Driver/PyTorch CUDA mismatch | Reinstall PyTorch with matching CUDA build |

---

## 1.12 What you have now

You can run training, you can run evaluation, your tests pass. The rest of the guide is going to explain **why every line of code exists.** From here, the lessons are conceptual — you'll be reading and writing math and code, but the environment is sorted.

Next: **[Chapter 02 — The Problem the Paper Solves](./02-the-problem.md)**.
