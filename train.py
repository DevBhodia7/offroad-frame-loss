"""Stage A: train the per-frame model (encoder + head).  Stage B: freeze the encoder, train one temporal block.

python train.py --data data --stage A --seed 0 --out runs
python train.py --data data --stage B --model cfc --seed 0 --out runs
"""
import argparse, os, random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ff_common import load_index, load_splits, make_keep, miou, conditions
from ff_data import FrameSet, ClipSet, load_sequences
from ff_models import Model, normalize, corrupt
from evaluate import run_condition


def save(path, model, a, n_classes):
    torch.save({"model": model.state_dict(), "kind": model.kind, "dim": model.dim, "n_classes": n_classes,
                "seed": a.seed, "cfc_impl": getattr(model.cell, "impl", None)}, path)


def train_a(a, index, splits, device, C):
    model = Model("perframe", n_classes=C, dim=a.dim, pretrained=not a.no_pretrained).to(device)
    dl = DataLoader(FrameSet(a.data, index, splits["train"], True), batch_size=a.bs, shuffle=True,
                    num_workers=a.workers, drop_last=True, pin_memory=(device == "cuda"))
    vl = DataLoader(FrameSet(a.data, index, splits["val"], False), batch_size=a.bs, shuffle=False, num_workers=a.workers)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr or 5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs * len(dl)))
    best, path = -1.0, os.path.join(a.out, f"A_s{a.seed}.pt")
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for img, lbl in dl:
            img, lbl = img.to(device), lbl.to(device)
            logits, _ = model.observe(normalize(img), torch.ones(img.shape[0], device=device))
            loss = F.cross_entropy(logits, lbl)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        model.eval()
        conf = torch.zeros(C * C, dtype=torch.long, device=device)
        with torch.no_grad():
            for img, lbl in vl:
                img, lbl = img.to(device), lbl.to(device)
                pred = model.observe(normalize(img), torch.ones(img.shape[0], device=device))[0].argmax(1)
                conf += torch.bincount(lbl.view(-1) * C + pred.view(-1), minlength=C * C)
        m = miou(conf.view(C, C).cpu().numpy())
        print(f"A ep {ep + 1}/{a.epochs} loss {tot / max(len(dl), 1):.4f} val mIoU {m:.2f}")
        if m > best:
            best = m
            save(path, model, a, C)
    print(f"stage A best val mIoU {best:.2f} -> {path}")


def train_b(a, index, splits, device, C):
    init = torch.load(a.init or os.path.join(a.out, f"A_s{a.seed}.pt"), map_location="cpu")
    model = Model(a.model, n_classes=C, dim=init["dim"], pretrained=False, freeze_encoder=True, cfc_impl=a.cfc_impl)
    sd = {k: v for k, v in init["model"].items() if a.model == "perframe" or not k.startswith("cell.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith("cell.") for k in missing), (missing, unexpected)
    model.to(device)
    if a.model == "cfc":
        print("CfC implementation:", model.cell.impl)
    dl = DataLoader(ClipSet(a.data, index, splits["train"], a.clip, max(1, a.clip // 2), True), batch_size=a.clip_bs,
                    shuffle=True, num_workers=a.workers, drop_last=True, pin_memory=(device == "cuda"))
    val = load_sequences(a.data, index, splits["val"])
    conds = [(i, c) for i, c in enumerate(conditions()) if c["name"] in ("full", "regular_50", "burst_50")]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr or 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.epochs * len(dl)))
    rng = np.random.default_rng(a.seed)
    g = torch.Generator().manual_seed(a.seed)
    q = "advance" if model.cell.time_aware else "hold"
    best, path = -1.0, os.path.join(a.out, f"{a.model}_s{a.seed}.pt")
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for img, lbl, times in dl:
            img, lbl, times = img.to(device), lbl.to(device), times.to(device)
            T = img.shape[1]
            keep = make_keep(T, float(rng.choice([1.0, 0.75, 0.5, 0.25])),
                             str(rng.choice(["regular", "random", "burst"])), rng)
            state, last_t, loss = None, None, 0.0
            for t in range(T):
                if keep[t]:
                    x = img[:, t]
                    if t > 0 and rng.random() < a.corrupt_p:          # some frames arrive degraded
                        x = corrupt(x, "mix", g)
                    dt = torch.ones(x.shape[0], device=device) if last_t is None else times[:, t] - last_t
                    logits, state = model.observe(normalize(x), dt, state)
                    last_t = times[:, t]
                else:
                    logits = model.missing(times[:, t] - last_t, state, advance=True)
                loss = loss + F.cross_entropy(logits, lbl[:, t])
            loss = loss / T
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        model.eval()
        m = float(np.mean([miou(run_condition(model, val, c, i, device, C, query=q)["conf"].sum(0)) for i, c in conds]))
        print(f"B[{a.model}] ep {ep + 1}/{a.epochs} loss {tot / max(len(dl), 1):.4f} val mIoU (full, 50% regular, 50% burst) {m:.2f}")
        if m > best:
            best = m
            save(path, model, a, C)
    print(f"stage B [{a.model}] best val mIoU {best:.2f} -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--stage", choices=["A", "B"], required=True)
    ap.add_argument("--model", choices=["perframe", "gru", "grudt", "cfc"], default="perframe")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--clip", type=int, default=8)
    ap.add_argument("--clip_bs", type=int, default=4)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--corrupt_p", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--init", default=None)
    ap.add_argument("--cfc_impl", default="auto", choices=["auto", "ncps", "own"])
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--splits", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits.json"))
    a = ap.parse_args()
    if a.epochs is None:
        a.epochs = 40 if a.stage == "A" else 15
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    os.makedirs(a.out, exist_ok=True)
    index = load_index(a.data)
    splits = load_splits(a.splits, index)
    C = len(index["groups"])
    (train_a if a.stage == "A" else train_b)(a, index, splits, device, C)


if __name__ == "__main__":
    main()
