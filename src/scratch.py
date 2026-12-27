"""Scratch ResNet-50 v2 on one VTAB-1K task: augmentation and learning-rate search on val200, then three refits.

Every run trains a randomly initialised pre-activation ResNet-50 v2 at 224 x 224 with Adam (weight decay 1e-4 on the
conv / linear weights), batch 256, bf16 autocast, no horizontal flip and a step schedule (x0.1 at 1/3, 2/3 and 0.95 of
the steps, no warmup), and is scored with four eval views (res224, cc224, res320, cc320) from the same weights.
  stage 1  six augmentations, crop {resize, mild, inception} x colour distortion {off, on}: lr 2e-4, 2,500 steps,
           train800, seed 0, scored on val200.
  stage 2  the picked augmentation at lr {2e-5, 2e-4}: 5,000 steps, train800, seed 0, scored on val200; picks the
           learning rate and the eval view.
  refits   the picked augmentation and learning rate: 5,000 steps, train800val200, seeds 0, 1, 2, scored on test.
A pick is the highest val200 accuracy, ties going to the lower val200 loss.

    python src/scratch.py --data /path/to/vtab-1k --task dtd --out runs/scratch [--device cuda] [--compile]

--data holds <task>/{train800,val200,train800val200,test}.txt, one "<relative image path> <label>" per line.
Writes to <out>/<task>/: log.txt; val.pt, the val200 logits of the stage-2 run at the picked learning rate and view;
test_s{0,1,2}.pt, the test logits of the refits at the picked view; result.json, the picks and every score.
Needs torch, numpy and pillow.
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

BATCH, WEIGHT_DECAY, LOG_EVERY = 256, 1e-4, 250


# ---- model ---------------------------------------------------------------------------------------------------------

def bn(c):
    return nn.BatchNorm2d(c, eps=1e-3, momentum=0.01)


class Unit(nn.Module):
    """Pre-activation bottleneck: BN-ReLU, then conv1x1, BN-ReLU-conv3x3 (zero-padded, strided), BN-ReLU-conv1x1.
    The shortcut is a strided conv1x1 of the pre-activation in the first unit of a block, else the input itself."""

    def __init__(self, cin, f, stride, proj):
        super().__init__()
        self.bn0, self.a = bn(cin), nn.Conv2d(cin, f, 1, bias=False)
        self.bnb, self.b = bn(f), nn.Conv2d(f, f, 3, stride, bias=False)
        self.bnc, self.c = bn(f), nn.Conv2d(f, 4 * f, 1, bias=False)
        self.proj = nn.Conv2d(cin, 4 * f, 1, stride, bias=False) if proj else None

    def forward(self, x):
        p = F.relu(self.bn0(x))
        sc = self.proj(p) if self.proj is not None else x
        h = self.a(p)
        h = self.b(F.pad(F.relu(self.bnb(h)), (1, 1, 1, 1)))
        return self.c(F.relu(self.bnc(h))) + sc


class R50v2(nn.Module):
    """ResNet-50 v2 on images in [0, 1], rescaled to [-1, 1]: conv7x7 stride 2 and max-pool 3x3 stride 2, each on a
    zero-padded input; blocks of 3, 4, 6, 3 units (64, 128, 256, 512 bottleneck channels), stride 2 in the first unit
    of blocks 2-4; BN-ReLU, global average, linear classifier. Convolutions are Kaiming-normal (fan-in); the
    classifier keeps PyTorch's default initialisation."""

    def __init__(self, ncls):
        super().__init__()
        self.root = nn.Conv2d(3, 64, 7, 2, bias=False)
        cin, blocks = 64, []
        for f, n, s in ((64, 3, 1), (128, 4, 2), (256, 6, 2), (512, 3, 2)):
            units = []
            for u in range(n):
                units.append(Unit(cin, f, s if u == 0 else 1, u == 0))
                cin = 4 * f
            blocks.append(nn.Sequential(*units))
        self.blocks = nn.ModuleList(blocks)
        self.bnf = bn(cin)
        self.fc = nn.Linear(cin, ncls)
        for mod in self.modules():
            if isinstance(mod, nn.Conv2d):
                nn.init.kaiming_normal_(mod.weight, mode='fan_in', nonlinearity='relu')

    def forward(self, x):
        h = self.root(F.pad(2 * x - 1, (3, 3, 3, 3)))
        h = F.max_pool2d(F.pad(h, (1, 1, 1, 1)), 3, 2)
        for b in self.blocks:
            h = b(h)
        return self.fc(F.relu(self.bnf(h)).mean((2, 3)))


# ---- data ----------------------------------------------------------------------------------------------------------
# Images are decoded at native size and resized exactly once, on the device, by a view: a function from a batch of
# equal-size images, (B, 3, H, W) float in [0, 1], to (B, 3, h, w) at a fixed output size.

POOL = ThreadPoolExecutor(16)


def read_split(root, task, split):
    """-> list of image paths, (N,) int64 labels."""
    d = os.path.join(root, task)
    paths, ys = [], []
    with open(os.path.join(d, f'{split}.txt')) as f:
        for line in f:
            path, label = line.split()
            paths.append(os.path.join(d, path))
            ys.append(int(label))
    return paths, torch.tensor(ys, dtype=torch.long)


def load_images(paths):
    """-> list of (3, H, W) uint8 RGB tensors, native size."""
    decode = lambda p: torch.from_numpy(np.asarray(Image.open(p).convert('RGB')).transpose(2, 0, 1).copy())
    return list(POOL.map(decode, paths))


class Bank:
    """Native-size uint8 images on the device, stacked per image size."""

    def __init__(self, imgs, dev):
        groups = {}                                    # image size -> indices, sizes in first-seen order
        for i, im in enumerate(imgs):
            groups.setdefault(tuple(im.shape), []).append(i)
        self.stacks = [torch.stack([imgs[i] for i in ix]).to(dev) for ix in groups.values()]
        self.gid = torch.empty(len(imgs), dtype=torch.long)
        self.pos = torch.empty(len(imgs), dtype=torch.long)
        for g, ix in enumerate(groups.values()):
            self.gid[ix] = g
            self.pos[ix] = torch.arange(len(ix))
        self.dev = dev

    def __len__(self):
        return len(self.gid)

    def views(self, b, view):
        """b: (B,) image indices on the cpu -> the view of those images, in the order of b (one call per size)."""
        g = self.gid[b]
        out = None
        for k in g.unique().tolist():
            sel = (g == k).nonzero()[:, 0]
            v = view(self.stacks[k][self.pos[b[sel]].to(self.dev)].float().div(255.0))
            if out is None:
                out = torch.empty(len(b), *v.shape[1:], device=self.dev)
            out[sel.to(self.dev)] = v
        return out


def resize_square(x, size):
    """Whole image -> size x size, aspect ratio not kept (antialiased bilinear)."""
    return F.interpolate(x, size=(size, size), mode='bilinear', align_corners=False, antialias=True)


def mild_crop(x, out=224):
    """Resize to 256 x 256, then a random out x out crop per image."""
    x = resize_square(x, 256)
    B, C, H, W = x.shape
    dev = x.device
    top = torch.randint(0, H - out + 1, (B,), device=dev)
    left = torch.randint(0, W - out + 1, (B,), device=dev)
    iy = (top[:, None] + torch.arange(out, device=dev))[:, None, :, None]
    ix = (left[:, None] + torch.arange(out, device=dev))[:, None, None, :]
    return x[torch.arange(B, device=dev)[:, None, None, None], torch.arange(C, device=dev)[None, :, None, None], iy, ix]


def inception_crop(x, out=224):
    """Per-image random crop of 8-100% of the native image area, aspect ratio 3/4-4/3 (log-uniform), sides clamped
    to the image, resized to out x out (bilinear)."""
    B, C, H, W = x.shape
    s = torch.empty(B, device=x.device).uniform_(0.08, 1.0) * (H * W)
    r = torch.exp(torch.empty(B, device=x.device).uniform_(math.log(3 / 4), math.log(4 / 3)))
    w = torch.sqrt(s * r).clamp(4, W)
    h = torch.sqrt(s / r).clamp(4, H)
    x0 = torch.rand(B, device=x.device) * (W - w)
    y0 = torch.rand(B, device=x.device) * (H - h)
    theta = torch.zeros(B, 2, 3, device=x.device)      # affine map from the output's [-1, 1] square to the crop box
    theta[:, 0, 0] = w / W
    theta[:, 1, 1] = h / H
    theta[:, 0, 2] = (2 * x0 + w) / W - 1
    theta[:, 1, 2] = (2 * y0 + h) / H - 1
    grid = F.affine_grid(theta, (B, C, out, out), align_corners=False)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='border', align_corners=False)


def color_distort(x):
    """Inception-style colour distortion: per-image random brightness (+-32/255), saturation and contrast
    (x0.5-1.5) and hue (+-0.2 of a turn, as a rotation in YIQ), in one of two orders per batch; clipped to [0, 1]."""
    B = len(x)
    u = lambda lo, hi: torch.empty(B, 1, 1, 1, device=x.device).uniform_(lo, hi)
    gray = lambda z: (0.299 * z[:, :1] + 0.587 * z[:, 1:2] + 0.114 * z[:, 2:3])

    def bright(z): return z + u(-32 / 255, 32 / 255)
    def sat(z): g = gray(z); return g + u(0.5, 1.5) * (z - g)
    def contrast(z): mu = z.mean((2, 3), keepdim=True); return mu + u(0.5, 1.5) * (z - mu)

    def hue(z):
        r, g, b = z[:, 0], z[:, 1], z[:, 2]
        yy = 0.299 * r + 0.587 * g + 0.114 * b
        i = 0.596 * r - 0.274 * g - 0.322 * b
        q = 0.211 * r - 0.523 * g + 0.312 * b
        th = u(-0.2, 0.2)[:, 0] * 2 * math.pi
        i, q = i * torch.cos(th) - q * torch.sin(th), i * torch.sin(th) + q * torch.cos(th)
        return torch.stack([yy + 0.956 * i + 0.621 * q, yy - 0.272 * i - 0.647 * q, yy - 1.106 * i + 1.703 * q], 1)

    order = (bright, sat, hue, contrast) if torch.rand(()) < 0.5 else (bright, contrast, sat, hue)
    for f in order:
        x = f(x)
    return x.clamp(0, 1)


def center_crop(x, small, crop):
    """Shorter side -> small, aspect ratio kept (antialiased bilinear), then the central crop x crop."""
    H, W = x.shape[2:]
    s = small / min(H, W)
    nh, nw = max(crop, round(H * s)), max(crop, round(W * s))
    x = F.interpolate(x, size=(nh, nw), mode='bilinear', align_corners=False, antialias=True)
    t, l = (nh - crop) // 2, (nw - crop) // 2
    return x[:, :, t:t + crop, l:l + crop]


CROPS = {'resize': partial(resize_square, size=224), 'mild': mild_crop, 'inception': inception_crop}
VIEWS = {'res224': partial(resize_square, size=224), 'cc224': partial(center_crop, small=256, crop=224),
         'res320': partial(resize_square, size=320), 'cc320': partial(center_crop, small=352, crop=320)}


# ---- one training run ----------------------------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, paths, dev, amp):
    """Eval-mode logits (float32, cpu) of the images at paths, streamed from disk -> {eval view: (N, classes)}."""
    model.eval()
    logits = {v: [] for v in VIEWS}
    for i in range(0, len(paths), 128):
        bank = Bank(load_images(paths[i:i + 128]), dev)
        for v, view in VIEWS.items():
            x = bank.views(torch.arange(len(bank)), view)
            with torch.autocast(**amp):
                logits[v].append(model(x.contiguous(memory_format=torch.channels_last)).float().cpu())
    model.train()
    return {v: torch.cat(parts) for v, parts in logits.items()}


def train_run(fit, held, seed, lr, steps, crop, distort, dev, compiled=False, log=print):
    """Trains on fit = (Bank, labels) and scores held = (image paths, labels) with every eval view.
    -> {view: {'acc', 'loss'}}, {view: logits}."""
    (bank, y), (paths, yh) = fit, held
    torch.manual_seed(seed)
    model = R50v2(int(max(y.max(), yh.max())) + 1).to(dev).to(memory_format=torch.channels_last)
    fwd = torch.compile(model) if compiled else model         # training forward only; evaluation runs eagerly
    weights = [p for p in model.parameters() if p.ndim > 1]   # conv and linear weights: decayed
    others = [p for p in model.parameters() if p.ndim <= 1]   # BatchNorm scales and offsets, classifier bias: not
    opt = torch.optim.Adam([dict(params=weights, weight_decay=WEIGHT_DECAY), dict(params=others, weight_decay=0.0)],
                           lr=lr)
    drops = (steps // 3, 2 * steps // 3, int(0.95 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.1 ** sum(k >= d for d in drops))
    amp = dict(device_type='cuda', dtype=torch.bfloat16, enabled=dev.startswith('cuda'))
    y = y.to(dev)
    window = torch.zeros((), device=dev)                      # sum of the training losses since the last log line
    model.train()
    for step in range(steps):
        b = torch.randint(0, len(bank), (BATCH,))             # every batch is drawn with replacement from the fit set
        x = bank.views(b, CROPS[crop])
        if distort:
            x = color_distort(x)
        with torch.autocast(**amp):
            out = fwd(x.contiguous(memory_format=torch.channels_last)).float()
        loss = F.cross_entropy(out, y[b.to(dev)])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        window += loss.detach()
        if (step + 1) % LOG_EVERY == 0:
            log(f'  step {step + 1} lr {sched.get_last_lr()[0]:.3g} train loss {float(window) / LOG_EVERY:.4f}')
            window.zero_()
        sched.step()
    logits = evaluate(model, paths, dev, amp)
    scores = {v: dict(acc=float((lg.argmax(1) == yh).float().mean()), loss=float(F.cross_entropy(lg, yh)))
              for v, lg in logits.items()}
    return scores, logits


# ---- search and refits ---------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='root of the preprocessed VTAB-1K release')
    ap.add_argument('--task', required=True)
    ap.add_argument('--out', required=True, help='results go to <out>/<task>/')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--compile', action='store_true', help='torch.compile the training forward (speed only)')
    a = ap.parse_args()
    out = os.path.join(a.out, a.task)
    if os.path.exists(os.path.join(out, 'result.json')):
        print(f'{a.task}: already finished')
        return
    os.makedirs(out, exist_ok=True)
    logfile = open(os.path.join(out, 'log.txt'), 'a')

    def log(msg):
        line = f'{time.strftime("%H:%M:%S")} {msg}'
        print(line, flush=True)
        logfile.write(line + '\n')
        logfile.flush()

    def run(name, fit, held, seed, lr, steps, crop, distort):
        log(f'{name}: crop {crop}, distort {distort}, lr {lr:g}, {steps} steps, seed {seed}')
        t = time.time()
        scores, logits = train_run(fit, held, seed, lr, steps, crop, distort, a.device, a.compile, log)
        log(f'{name}: ' + ', '.join(f'{v} acc {100 * s["acc"]:.2f} loss {s["loss"]:.4f}' for v, s in scores.items())
            + f' ({(time.time() - t) / 60:.1f} min)')
        return scores, logits

    best = lambda d: max(d, key=lambda k: (d[k]['acc'], -d[k]['loss']))     # highest accuracy, ties -> lower loss
    top = lambda scores: scores[best(scores)]                              # a run's score at its best eval view
    paths, y = read_split(a.data, a.task, 'train800')
    fit, val = (Bank(load_images(paths), a.device), y), read_split(a.data, a.task, 'val200')
    stage1 = {}
    for crop in CROPS:
        for distort in (0, 1):
            stage1[crop, distort] = run('stage 1, val200', fit, val, 0, 2e-4, 2500, crop, distort)[0]
    crop, distort = best({k: top(s) for k, s in stage1.items()})
    log(f'picked crop {crop}, distort {distort}')
    stage2 = {lr: run('stage 2, val200', fit, val, 0, lr, 5000, crop, distort) for lr in (2e-5, 2e-4)}
    lr = best({k: top(s) for k, (s, _) in stage2.items()})
    view = best(stage2[lr][0])
    log(f'picked lr {lr:g}, view {view}')
    torch.save(dict(logits=stage2[lr][1][view], labels=val[1]), os.path.join(out, 'val.pt'))
    paths, y = read_split(a.data, a.task, 'train800val200')
    fit, test = (Bank(load_images(paths), a.device), y), read_split(a.data, a.task, 'test')
    test_acc = {}
    for seed in (0, 1, 2):
        scores, logits = run('refit, test', fit, test, seed, lr, 5000, crop, distort)
        torch.save(dict(logits=logits[view], labels=test[1]), os.path.join(out, f'test_s{seed}.pt'))
        test_acc[seed] = scores[view]['acc']
    log(f'test accuracy at {view}: ' + ', '.join(f'seed {s} {100 * acc:.2f}' for s, acc in test_acc.items()))
    with open(os.path.join(out, 'result.json'), 'w') as f:
        json.dump(dict(task=a.task, crop=crop, distort=distort, lr=lr, view=view, val_acc=stage2[lr][0][view]['acc'],
                       test_acc=test_acc, stage1={f'{c}_d{d}': s for (c, d), s in stage1.items()},
                       stage2={f'{k:g}': s for k, (s, _) in stage2.items()}, torch=torch.__version__), f, indent=1)


if __name__ == '__main__':
    main()
