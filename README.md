# Low-Data Visual Adaptation with Strong Full Fine-Tuning and Ensembling Baselines

[![arXiv](https://img.shields.io/badge/arXiv-2612.45329-b31b1b.svg)](https://arxiv.org/pdf/2612.45329)

Official code for [Low-Data Visual Adaptation with Strong Full Fine-Tuning and Ensembling Baselines](https://arxiv.org/pdf/2612.45329), reproducing our revised full fine-tuning (FFT), PEFT, scratch-network, and ensemble baselines on VTAB-1K across four published pipelines (`EVA`, `Mai et al.`, `Adapter+`, and `VPT`).

![VTAB-1K Results Overview](assets/results.png)

## Run

Requires Linux, NVIDIA GPUs (80 GB for DINOv2-g/14), `git`, `curl`, and [`uv`](https://docs.astral.sh/uv/).

```bash
./run.sh setup                       # clone + patch pipelines at pinned commits, create envs, fetch VTAB-1K

./run.sh eva          --task dtd     # omit --task to run all 19 VTAB-1K tasks
./run.sh mai          --task dtd
./run.sh adapter_plus --task dtd
./run.sh vpt          --task dtd
./run.sh scratch      --task dtd

.venv-eva/bin/python src/ensemble.py # cross-model and 3-seed ensembles from saved logits (CPU)
.venv-eva/bin/python src/tables.py   # aggregate finished runs -> results/runs.csv and paper tables
```

Options:
- `--task NAME`: run a single VTAB-1K task (default: all 19).
- `--arm NAME`: run one arm (`original`, `revised`, or `peft`; for `vpt`, also `corrected`, `head_lr`, `lower_lr`, `both`, with `--arm revised` running all four).
- `--data DIR`: use an existing local copy of the preprocessed VTAB-1K release instead of downloading (`setup` verifies split SHA-256 checksums against `configs/vtab1k_release.json`).

Jobs run across all visible GPUs (`JOBS_PER_GPU=N` to run multiple jobs per GPU), skip finished work on restart, and log to `runs/run.log` and `runs/logs/`.

## What the patches change

| Patch | The method | Everything else in the patch |
|---|---|---|
| `patches/eva.patch` | Optional head learning rate: 5 lines in `optims/__init__.py`, 1 in the trainer, 4 in `resolve_gridsearch_processor.py` (skipping the duplicate `lr=5e-4, headlr=1e-3` cell) | Saves the evaluation logits of each run (for the ensembles). Accepts 6,084 Caltech101 test images (matching the shared VTAB-1K release, where EVA's code asserts 6,085). Computes EVA's per-layer PCA on GPU (`_GpuPCA` in `eva_linear.py`: exact float64 covariance `eigh`, ~1 min vs ~3 h on CPU). Keeps idle GPU runners alive in `runner.py` while other GPUs finish running or expanding configs |
| `patches/mai.patch` | Optional head learning rate: 6 lines in `build_model.py` | Removes one unused `tkinter` import |
| `patches/adapter_plus.patch` | Optional head learning rate: 13 lines in `adaptermodel.py` | Reads the shared VTAB-1K image folders instead of TFDS (`data/list_dataset.py`: same bilinear resize to 224, but with half-pixel centres, which their TF1 resize lacks) |
| `patches/vpt.patch` | Optional head learning rate: 6 lines in `optimizer.py`. Optional corrections: input mean and std as config values, small head initialization (2 lines in `tune_vtab.py`) | Reads the shared VTAB-1K image folders instead of TFDS (`list_dataset.py`: same bilinear resize to 224, but with half-pixel centres, which their TF1 resize lacks). Search grid and stage as command-line options, tuning seed 42 (theirs is unseeded), test set evaluated only after the last epoch (the one they report). Removes one unused `turtle` import |

## Structure

- `run.sh`: setup and runner entry point (pinned upstream commits and CLI grids at top of file).
- `patches/`: minimal patches applied to each cloned upstream repository (see table above).
- `configs/`: original and revised YAML configs and VTAB-1K split checksums.
- `src/`: scratch ResNet-50 v2 training (`scratch.py`), logit ensembling (`ensemble.py`), VTAB-1K fetcher (`get_data.py`), and table generation (`tables.py`).
- `envs/`: pinned per-pipeline Python dependencies installed with `uv`.

## Upstream code

No upstream code is vendored here; `./run.sh setup` clones each repository at a pinned commit (`BenediktAlkin/vtab1k-pytorch` MIT, `visinf/adapter_plus` Apache-2.0, `KMnP/vpt` CC BY-NC 4.0, `OSU-MLB/ViT_PEFT_Vision` no license file).

## Citation

If you find this work or code useful, please cite:

```bibtex
@article{alsibassi2026lowdata,
  title   = {Low-Data Visual Adaptation with Strong Full Fine-Tuning and Ensembling Baselines},
  author  = {Hadi Alsibassi and Nawaf Ahmed and Hassan Ismail},
  journal = {arXiv preprint arXiv:2612.45329},
  year    = {2026}
}
```
