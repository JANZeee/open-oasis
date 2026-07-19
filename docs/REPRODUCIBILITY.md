# Fixed-f02 reproducibility

This branch is a compact research release for one fixed Minecraft scene. It is
not a cross-scene benchmark and does not support claims of general 3D memory.

## Environment

Python 3.12 and Apple Silicon/MPS were used for the reported run. Create an
isolated environment and install the project:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

`requirements-lock.txt` records the versions in the publishing environment.
The broader constraints in `pyproject.toml` are more portable.

## Base weights

The multi-gigabyte upstream OASIS and VAE weights are intentionally excluded:

```bash
python scripts/download_weights.py
```

The downloader uses the official `Etched/oasis-500m` Hugging Face repository.
The reported local run used legacy `.pt` serializations with these SHA-256
digests:

- `oasis500m.pt`: `7890c09c2affea1ea1c70698b611d48e2168adb02f7572e902d85fb1d4719486`
- `vit-l-20.pt`: `bd9edac4c9ddb671541356da4e4b676a0bf9a94432ed83cf93e5e3c6804bb220`

To use those exact local files, set `OASIS_CHECKPOINT` and
`OASIS_VAE_CHECKPOINT`. The scripts otherwise use the official `.safetensors`
filenames from `configs/fixed_f02.yaml`.

## Integrity and quick checks

```bash
python scripts/run_demo.py --check-only
python scripts/run_tests.py
```

The first command validates every bundled fixed-f02 checkpoint, frame, latent,
report, and evidence file against `reproduction/fixed_f02/MANIFEST.sha256`.
It does not require the upstream base weights.

## Runs

Canonical seed:

```bash
python scripts/run_demo.py --config configs/fixed_f02.yaml
```

Three-seed aggregation:

```bash
python scripts/evaluate_multiseed.py --config configs/fixed_f02.yaml
```

Five component conditions and attribution report:

```bash
python scripts/evaluate_ablation.py --config configs/fixed_f02.yaml
```

Generated files are written below `outputs/` and are ignored by Git. Full model
runs are computationally expensive; the bundled `reproduction/fixed_f02/evidence`
directory permits result inspection without rerunning them.

## Expected scope

The canonical run should report `PASS_LARGE_ANGLE_PILOT`. The archived
three-seed result reports `PASS_FIXED_SCENE_MULTI_SEED`. These labels only mean
that preregistered checks passed for this fixed f02 setup. The evaluation uses
reference-conditioned diagnostics derived from the same intact/destroyed image
pair, so it is not an independent generalization test.
