"""Collect every finished run under runs/ into results/runs.csv and print the paper's tables from it.

    python src/tables.py [--runs runs] [--out results]

runs.csv has one row per training run: pipeline, arm (original / revised / peft / scratch; more for VPT), task, stage (tune /
refit), config, seed, acc, acc_last_epoch. acc is the accuracy (%) the pipeline reports: val200 for tuning runs and
test for refits, at the final epoch, except Mai et al. refits, which report the best test epoch (their final-epoch
accuracy is in acc_last_epoch). Tasks that have not finished are left out of every table.
"""
import argparse
import ast
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

GROUPS = {
    "Natural": ["cifar", "caltech101", "dtd", "oxford_flowers102", "oxford_iiit_pet", "svhn", "sun397"],
    "Specialized": ["patch_camelyon", "eurosat", "resisc45", "diabetic_retinopathy"],
    "Structured": ["clevr_count", "clevr_dist", "dmlab", "kitti", "dsprites_loc", "dsprites_ori", "smallnorb_azi",
                   "smallnorb_ele"],
}
TASKS = [task for group in GROUPS.values() for task in group]
CLASSES = dict(cifar=100, caltech101=102, dtd=47, oxford_flowers102=102, oxford_iiit_pet=37, svhn=10, sun397=397,
               patch_camelyon=2, eurosat=10, resisc45=45, diabetic_retinopathy=5, clevr_count=8, clevr_dist=6, dmlab=6,
               kitti=4, dsprites_loc=16, dsprites_ori=16, smallnorb_azi=18, smallnorb_ele=9)
REFIT_SEEDS = dict(eva=[0, 1, 2, 3, 4], mai=[42, 43, 44], adapter_plus=[18, 45, 25], vpt=[42, 44, 82, 100, 800],
                   scratch=[0, 1, 2])
VPT_BLOCKS = ("corrected", "lower_lr", "head_lr", "both")
VPT_ARMS = ["original", "corrected", "head_lr", "lower_lr", "both", "revised", "peft"]
FIELDS = ["pipeline", "arm", "task", "stage", "config", "seed", "acc", "acc_last_epoch"]


def eva_rows(runs):
    """The pipeline writes one yaml per run, named <name>__<name>__<stage>__<config>_seed=<seed>.yaml, with its result."""
    import yaml
    arms = {"fft_original": "original", "fft_revised": "revised", "eva": "peft"}
    for path in sorted((runs / "eva" / "work").glob("**/*__run_*__*.yaml")):
        name, _, stage, params = path.stem.split("__")
        result = yaml.safe_load(path.read_text()).get("result")
        if isinstance(result, float):
            prefix = next(p for p in arms if name.startswith(p + "_"))
            config, seed = params.rsplit("_seed=", 1)
            yield dict(pipeline="eva", arm=arms[prefix], task=name[len(prefix) + 1:],
                       stage="tune" if stage == "run_tune" else "refit", config=config, seed=int(seed), acc=100 * result)


def mai_rows(runs):
    """Their tuner writes tune_summary.csv (one row per configuration) and, per final run, final_summary.csv."""
    for done in sorted((runs / "mai").glob("*_s*/processed_vtab/*/*/final_result.json")):
        arm, seed = done.parts[-5].rsplit("_s", 1)
        base = dict(pipeline="mai", arm=arm, task=done.parts[-3])
        picked = json.loads(done.read_text())["best_tune"]
        config = lambda d: "_".join(f"{k}={v}" for k, v in sorted(d.items()))
        if seed == "42":   # the other seeds reuse this tuning
            for row in csv.DictReader(open(done.parent / "tune_summary.csv")):
                yield dict(base, stage="tune", config=config(ast.literal_eval(row["param_set"])), seed=42,
                           acc=float(row["val_top1"]))
        final = list(csv.DictReader(open(done.parent / "final_summary.csv")))[-1]
        yield dict(base, stage="refit", config=config(picked), seed=int(seed), acc=float(final["test_best_top1"]),
                   acc_last_epoch=float(final["test_top1"]))


def adapter_plus_rows(runs):
    """Each run directory holds the metrics.csv of their Lightning logger; the last val/accuracy is the result."""
    for done in sorted((runs / "adapter_plus").glob("*/*/*/done")):
        arm, task, run = done.parts[-4:-1]
        rows = csv.DictReader(open(done.parent / "logs" / "metrics.csv"))
        acc = [100 * float(r["val/accuracy"]) for r in rows if r.get("val/accuracy")][-1]
        base = dict(pipeline="adapter_plus", arm=arm, task=task, acc=acc)
        if run.startswith("tune_lr"):
            yield dict(base, stage="tune", config=f"lr={run[len('tune_lr'):]}", seed=18)
        elif run.startswith("tune_r"):
            yield dict(base, stage="tune", config=f"r={run[len('tune_r'):]}", seed=18)
        else:
            picked_lr = done.parent.parent / "picked_lr.txt"
            picked_r = done.parent.parent / "picked_r.txt"
            cfg = f"lr={picked_lr.read_text().strip()}" if picked_lr.exists() else \
                  f"r={picked_r.read_text().strip()}" if picked_r.exists() else ""
            yield dict(base, stage="refit", config=cfg, seed=int(run[len("seed"):]))


def vpt_rows(runs):
    """Their tuner writes <arm>_val (tuning) and <arm>_finalfinal (refits) / task / backbone / lr_wd / run / eval_results.pth."""
    import torch
    for path in sorted((runs / "vpt").glob("*/*/*/*/run*/eval_results.pth")):
        arm, stage = path.parts[-6].rsplit("_", 1)
        split, run = ("val", 0) if stage == "val" else ("test", int(path.parent.name[len("run"):]) - 1)
        results = torch.load(path, map_location="cpu", weights_only=False)
        task = path.parts[-5][len("vtab-"):]
        if "epoch_99" in results:
            acc = 100 * float(results["epoch_99"]["classification"][f"{split}_vtab-{task}"]["top1"])
        else:   # their trainer stops at the first infinite or NaN loss: count the run as ending at chance
            print(f"diverged, counted as chance: {path.parent}")
            acc = 100 / CLASSES[task]
        yield dict(pipeline="vpt", arm=arm, task=task, stage="tune" if stage == "val" else "refit",
                   config=path.parts[-3], seed=REFIT_SEEDS["vpt"][run], acc=acc)


def scratch_rows(runs):
    for done in sorted((runs / "scratch").glob("*/result.json")):
        r = json.loads(done.read_text())
        base = dict(pipeline="scratch", arm="scratch", task=r["task"])
        for stage in ("stage1", "stage2"):
            for name, views in r[stage].items():
                best = max(views.values(), key=lambda s: (s["acc"], -s["loss"]))
                yield dict(base, stage="tune", config=f"{stage}_{name}", seed=0, acc=100 * best["acc"])
        config = f"crop={r['crop']}_distort={r['distort']}_lr={r['lr']:g}_view={r['view']}"
        for seed, acc in r["test_acc"].items():
            yield dict(base, stage="refit", config=config, seed=int(seed), acc=100 * acc)


def mean_std(values):
    return f"{statistics.mean(values):5.1f} ±{statistics.stdev(values):4.1f}" if len(values) > 1 else f"{values[0]:5.1f}      "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    rows = [r for collect in (eva_rows, mai_rows, adapter_plus_rows, vpt_rows, scratch_rows) for r in collect(runs)]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, restval="")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} finished runs -> {out / 'runs.csv'}")

    refits = defaultdict(dict)   # (pipeline, arm) -> task -> {seed: row}, only tasks with every refit seed
    tunes = defaultdict(list)    # (pipeline, arm) -> rows
    for r in rows:
        if r["stage"] == "tune":
            tunes[r["pipeline"], r["arm"]].append(r)
        else:
            refits[r["pipeline"], r["arm"]].setdefault(r["task"], {})[r["seed"]] = r
    for key in refits:
        refits[key] = {t: s for t, s in refits[key].items() if sorted(s) == sorted(REFIT_SEEDS[key[0]])}

    # VPT revised FFT (all 16 configurations): select among the four corrected blocks by val200 accuracy
    # (ties go to the lower backbone rate, then to the tied head rate).
    vpt_val = {(a, r["task"], r["config"]): r["acc"] for a in VPT_BLOCKS for r in tunes["vpt", a]}
    for task in TASKS:
        if all(task in refits.get(("vpt", a), {}) for a in VPT_BLOCKS) and all(
            (a, task, next(iter(refits["vpt", a][task].values()))["config"]) in vpt_val for a in VPT_BLOCKS
        ):
            def block_key(a):
                cfg = next(iter(refits["vpt", a][task].values()))["config"]
                lr = float(re.search(r"lr([^_]+)_wd", cfg).group(1))
                return (-vpt_val[a, task, cfg], lr, a in ("head_lr", "both"))
            win = min(VPT_BLOCKS, key=block_key)
            head = "tied" if win in ("corrected", "lower_lr") else "1e-3"
            refits["vpt", "revised"][task] = {
                s: dict(r, arm="revised", config=f"{r['config']}_head={head}")
                for s, r in refits["vpt", win][task].items()
            }
            tunes["vpt", "revised"].extend(
                dict(r, arm="revised") for a in VPT_BLOCKS for r in tunes["vpt", a] if r["task"] == task
            )

    for pipeline, arms in (("eva", ["original", "revised", "peft"]), ("mai", ["original", "revised", "peft"]),
                           ("adapter_plus", ["original", "revised", "peft"]), ("vpt", VPT_ARMS), ("scratch", ["scratch"])):
        arms = [a for a in arms if refits.get((pipeline, a))]
        if not arms:
            continue
        seeds = REFIT_SEEDS[pipeline]
        print(f"\nTest accuracy (%), {pipeline}: mean ± std over refit seeds {seeds}")
        print(f"{'':22s}" + "".join(f"{a:>14s}" for a in arms))
        for task in TASKS:
            cells = [mean_std([refits[pipeline, a][task][s]["acc"] for s in seeds]) if task in refits[pipeline, a]
                     else "" for a in arms]
            if any(cells):
                print(f"{task:22s}" + "".join(f"{c:>14s}" for c in cells))
        for label, group in [*GROUPS.items(), ("19-task mean", TASKS)]:
            cells = []
            for a in arms:
                done = refits[pipeline, a]
                if all(t in done for t in group):   # the std is over seeds, of the mean over tasks
                    cells.append(mean_std([statistics.mean(done[t][s]["acc"] for t in group) for s in seeds]))
                else:
                    cells.append(f"{sum(t in done for t in group)}/{len(group)} tasks")
            print(f"{label:22s}" + "".join(f"{c:>14s}" for c in cells))
        if pipeline == "mai":
            last = [statistics.mean(r["acc_last_epoch"] for s in refits["mai", a].values() for r in s.values()) for a in arms]
            print(f"{'final epoch, mean':22s}" + "".join(f"{v:9.1f}     " for v in last) + " (over finished tasks)")

    print("\nFFT runs ending at chance: normalised accuracy (acc - 1/C) / (1 - 1/C) <= 0.05, final epoch")
    chance = lambda r, key: (r[key] / 100 - 1 / CLASSES[r["task"]]) / (1 - 1 / CLASSES[r["task"]]) <= 0.05
    for pipeline in ("eva", "mai", "adapter_plus", "vpt"):
        cells = []
        for stage in ("tune", "refit"):
            for arm in ("original", "revised"):
                group = tunes[pipeline, arm] if stage == "tune" else \
                    [r for s in refits.get((pipeline, arm), {}).values() for r in s.values()]
                key = "acc_last_epoch" if pipeline == "mai" and stage == "refit" else "acc"
                cells.append(f"{stage} {arm} {sum(chance(r, key) for r in group)}/{len(group)}" if group else f"{stage} {arm} -")
        print(f"{pipeline:14s}" + "   ".join(cells))

    print("\nSelected configurations (revised FFT, scratch)")
    for task in TASKS:
        picks = [f"{p}: {next(iter(refits[p, a][task].values()))['config']}"
                 for p, a in (("eva", "revised"), ("mai", "revised"), ("adapter_plus", "revised"), ("vpt", "revised"),
                              ("scratch", "scratch"))
                 if task in refits.get((p, a), {})]
        if picks:
            print(f"{task:22s}" + "   ".join(picks))

    if (out / "ensembles.json").exists():
        ensembles = json.loads((out / "ensembles.json").read_text())
        print("\nEnsembles, EVA pipeline: test accuracy (%), mean over seeds 0, 1, 2; ± is the std of the 19-task mean")
        print(f"{'':8s}" + "".join(f"{g:>13s}" for g in GROUPS) + f"{'19-task mean':>16s}")
        for name, done in ensembles.items():
            if all(t in done for t in TASKS):
                n = len(next(iter(done.values()))["test_acc"])
                group_mean = lambda group: [statistics.mean(done[t]["test_acc"][s] for t in group) for s in range(n)]
                print(f"{name:8s}" + "".join(f"{statistics.mean(group_mean(g)):13.1f}" for g in GROUPS.values())
                      + f"{mean_std(group_mean(TASKS)):>16s}")
            elif done:
                n = len(next(iter(done.values()))["test_acc"])
                vals = [statistics.mean(done[t]["test_acc"][s] for t in done) for s in range(n)]
                print(f"{name:8s}  {len(done):2d}/19 tasks  mean {mean_std(vals)}")
            else:
                print(f"{name:8s}  0/19 tasks")


if __name__ == "__main__":
    main()
