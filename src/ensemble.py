"""Ensembles of the EVA-pipeline models and the scratch networks, from the logits saved by the runs.

Members: S scratch ResNet-50 v2, O original FFT, P EVA, F revised FFT. For one task and one set of members:
  1. each member's temperature minimises its own val200 log-loss over 1/tau in {2^(k/4)}, k = -16..8;
  2. the weights minimise, on a 0.1-step simplex, the val200 log-loss of the weighted sum of the members'
     temperature-scaled log-probabilities, renormalised over classes;
  3. temperatures and weights are fitted on the members' seed-0 train800 models and applied unchanged to their
     train800val200 refits at seeds 0, 1, 2 (seed i of one member with seed i of the others), scored on test.
Ties go to the first entry of the grid. A head with fewer outputs than the task has classes (SUN397's training
splits miss one class) gets about zero probability for the missing ones.

    python src/ensemble.py [--runs runs] [--out results/ensembles.json]
"""
import argparse
import itertools
import json
from pathlib import Path

import torch
import torch.nn.functional as F

EVA_NAMES = {"O": "fft_original", "P": "eva", "F": "fft_revised"}
ENSEMBLES = ["S", "O", "P", "F", "O+S", "P+S", "F+S", "O+P", "F+P", "O+P+S", "F+P+S"]
SEED_ENSEMBLES = ["3xS", "3xO", "3xP", "3xF"]
INVERSE_TEMPERATURES = [2 ** (k / 4) for k in range(-16, 9)]
TASKS = ["caltech101", "cifar", "clevr_count", "clevr_dist", "diabetic_retinopathy", "dmlab", "dsprites_loc",
         "dsprites_ori", "dtd", "eurosat", "kitti", "oxford_flowers102", "oxford_iiit_pet", "patch_camelyon",
         "resisc45", "smallnorb_azi", "smallnorb_ele", "sun397", "svhn"]


def member_files(runs, member, task, seed):
    """(val200 logits of the seed-0 train800 model, test logits of the train800val200 refit at this seed)"""
    if member == "S":
        return runs / "scratch" / task / "val.pt", runs / "scratch" / task / f"test_s{seed}.pt"
    # EVA pipeline: the refits carry the selected configuration in their file name; the tuning run of the same
    # configuration at seed 0 is the train800 model
    name = f"{EVA_NAMES[member]}_{task}"
    logits = runs / "eva" / "work" / "logits"
    refits = sorted(logits.glob(f"{name}__{name}__run_eval__*_seed=0.pt"))
    if len(refits) != 1:
        return logits / "missing", logits / "missing"
    config = refits[0].name[: -len("_seed=0.pt")]
    return logits / f"{config.replace('__run_eval__', '__run_tune__')}_seed=0.pt", logits / f"{config}_seed={seed}.pt"


def load(path, num_classes=None):
    saved = torch.load(path, map_location="cpu")
    logits, labels = saved["logits"].float(), saved["labels"].long()
    if num_classes is not None and logits.shape[1] < num_classes:
        missing = logits.new_full((len(logits), num_classes - logits.shape[1]), -1e4)
        logits = torch.cat([logits, missing], 1)
    return logits, labels


def log_loss(scores, labels):
    return float(F.cross_entropy(scores, labels))


def ensemble(files):
    """files: [(val, test per seed)] per member. Returns test accuracy (%) per seed, 1/tau per member, weights."""
    num_classes = max(load(path)[0].shape[1] for val, tests in files for path in [val, *tests])
    val = [load(v, num_classes) for v, _ in files]
    val_labels = val[0][1]
    assert all(torch.equal(labels, val_labels) for _, labels in val)
    inv_tau = [min(INVERSE_TEMPERATURES, key=lambda a: log_loss(a * logits, val_labels)) for logits, _ in val]
    val_logp = [F.log_softmax(a * logits, 1) for a, (logits, _) in zip(inv_tau, val)]
    simplex = [tuple(c / 10 for c in cs) for cs in itertools.product(range(11), repeat=len(files)) if sum(cs) == 10]
    combine = lambda weights, logps: sum(w * lp for w, lp in zip(weights, logps))
    weights = min(simplex, key=lambda w: log_loss(combine(w, val_logp), val_labels))
    accuracy = []
    for seed in range(len(files[0][1])):
        test = [load(tests[seed], num_classes) for _, tests in files]
        test_labels = test[0][1]
        assert all(torch.equal(labels, test_labels) for _, labels in test)
        test_logp = [F.log_softmax(a * logits, 1) for a, (logits, _) in zip(inv_tau, test)]
        accuracy.append(100 * (combine(weights, test_logp).argmax(1) == test_labels).float().mean().item())
    return accuracy, inv_tau, list(weights)


def seed_ensemble(val_path, test_paths):
    """Equal-weight (1/M) ensemble of M refit seeds of one model, using its seed-0 val temperature."""
    num_classes = max(load(path)[0].shape[1] for path in [val_path, *test_paths])
    val_logits, val_labels = load(val_path, num_classes)
    inv_tau = min(INVERSE_TEMPERATURES, key=lambda a: log_loss(a * val_logits, val_labels))
    test = [load(path, num_classes) for path in test_paths]
    test_labels = test[0][1]
    assert all(torch.equal(labels, test_labels) for _, labels in test)
    combined = sum(F.log_softmax(inv_tau * logits, 1) for logits, _ in test)
    accuracy = 100 * (combined.argmax(1) == test_labels).float().mean().item()
    return [accuracy], [inv_tau], [1 / len(test_paths)] * len(test_paths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/ensembles.json")
    args = ap.parse_args()
    runs = Path(args.runs)
    results = {}
    for name in ENSEMBLES:
        results[name] = {}
        for task in TASKS:
            files = [(member_files(runs, m, task, 0)[0], [member_files(runs, m, task, s)[1] for s in (0, 1, 2)])
                     for m in name.split("+")]
            if not all(path.exists() for val, tests in files for path in [val, *tests]):
                continue
            accuracy, inv_tau, weights = ensemble(files)
            results[name][task] = dict(test_acc=accuracy, inverse_temperature=inv_tau, weights=weights)
        done = results[name]
        if done:
            per_seed = [sum(r["test_acc"][s] for r in done.values()) / len(done) for s in (0, 1, 2)]
            print(f"{name:6s} {len(done):2d} tasks  mean test accuracy {sum(per_seed) / 3:.2f}")
    for name in SEED_ENSEMBLES:
        member = name[2:]
        results[name] = {}
        for task in TASKS:
            val_path = member_files(runs, member, task, 0)[0]
            test_paths = [member_files(runs, member, task, s)[1] for s in (0, 1, 2)]
            if not all(path.exists() for path in [val_path, *test_paths]):
                continue
            accuracy, inv_tau, weights = seed_ensemble(val_path, test_paths)
            results[name][task] = dict(test_acc=accuracy, inverse_temperature=inv_tau, weights=weights)
        done = results[name]
        if done:
            mean = sum(r["test_acc"][0] for r in done.values()) / len(done)
            print(f"{name:6s} {len(done):2d} tasks  mean test accuracy {mean:.2f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
