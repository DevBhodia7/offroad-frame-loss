"""Evaluate one trained model under every frame-loss and frame-fault condition.

python evaluate.py --data data --ckpt runs/cfc_s0.pt --out runs/results/cfc_s0.json
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F

from ff_common import (NB, STALE_BINS, load_index, load_splits, make_keep, conditions, has_missing,
                       miou, iou_per_class, ece, auroc)
from ff_data import load_sequences
from ff_models import Model, normalize, corrupt

MASK_SEED = 1234          # every model and every training seed faces the same missing frames
TEMPS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)


def load_model(path, device):
    ck = torch.load(path, map_location="cpu")
    model = Model(ck["kind"], n_classes=ck["n_classes"], dim=ck["dim"], pretrained=False,
                  cfc_impl=ck.get("cfc_impl") or "auto")
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


@torch.no_grad()
def run_condition(model, seqs, cond, ci, device, n_classes, query="hold", temp=1.0):
    """Run every sequence in frame order under one condition and accumulate counts."""
    C = n_classes
    conf = torch.zeros(STALE_BINS, C * C, dtype=torch.long, device=device)
    hist = torch.zeros(2, 2, 2 * NB, dtype=torch.long, device=device)      # [raw|calibrated][seen|stale][wrong|correct x NB]
    processed = total = 0
    spent = 0.0
    for si, seq in enumerate(seqs):
        n = len(seq["time"])
        rng = np.random.default_rng([MASK_SEED, si, ci])
        keep = make_keep(n, cond["rate"], cond["pattern"], rng)
        bad = np.zeros(n, bool)
        if cond.get("corrupt"):
            k = int(round(cond["frac"] * (n - 1)))
            bad[rng.choice(np.arange(1, n), size=k, replace=False)] = True
            if cond["mode"] == "gate":                    # the quality gate drops the bad frames
                keep &= ~bad
        g = torch.Generator().manual_seed(MASK_SEED + 1000 * si + ci)
        state, last_t, stale = None, None, 0
        for i in range(n):
            lbl = seq["lbl"][i].to(device).long()
            t = float(seq["time"][i])
            if keep[i]:
                img = seq["img"][i:i + 1].to(device).float().div(255)
                if bad[i]:
                    img = corrupt(img, cond["corrupt"], g)
                dt = torch.tensor([1.0 if last_t is None else t - last_t], device=device)
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                logits, state = model.observe(normalize(img), dt, state)
                if device == "cuda":
                    torch.cuda.synchronize()
                spent += time.perf_counter() - t0
                last_t, stale = t, 0
                processed += 1
            else:
                dt = torch.tensor([t - last_t], device=device)
                logits = model.missing(dt, state, advance=(query == "advance"))
                stale += 1
            total += 1
            pred = logits.argmax(1)[0]
            ok = (pred == lbl).view(-1).long()
            conf[min(stale, STALE_BINS - 1)] += torch.bincount(lbl.view(-1) * C + pred.view(-1), minlength=C * C)
            for k, tt in enumerate((1.0, temp)):
                c = F.softmax(logits[0] / tt, 0).max(0)[0].view(-1)
                b = (c * NB).long().clamp(max=NB - 1)
                hist[k, min(stale, 1)] += torch.bincount(b + NB * ok, minlength=2 * NB)
    return {"conf": conf.view(STALE_BINS, C, C).cpu().numpy(), "hist": hist.cpu().numpy(),
            "processed": processed, "total": total, "ms": 1000.0 * spent / max(processed, 1)}


def summarise(acc):
    conf, hist = acc["conf"], acc["hist"]
    all_c = conf.sum(0)
    out = {"miou_all": miou(all_c), "miou_seen": miou(conf[0]),
           "miou_unseen": miou(conf[1:].sum(0)) if conf[1:].sum() > 0 else None,
           "iou_per_class": [None if np.isnan(v) else round(float(v) * 100, 2) for v in iou_per_class(all_c)],
           "miou_by_stale": [miou(conf[s]) if conf[s].sum() > 0 else None for s in range(STALE_BINS)],
           "frames_by_stale": [int(conf[s].sum()) for s in range(STALE_BINS)],
           "processed_share": acc["processed"] / max(acc["total"], 1), "ms_per_processed_frame": acc["ms"],
           "conf_by_stale": conf.tolist()}
    for k, name in enumerate(("raw", "cal")):
        wrong, right = hist[k][:, :NB].sum(0), hist[k][:, NB:].sum(0)
        out[f"ece_{name}"], out[f"auroc_{name}"] = ece(right, wrong), auroc(right, wrong)
        if hist[k][1].sum() > 0:                           # frames the model did not see
            out[f"ece_{name}_unseen"] = ece(hist[k][1][NB:], hist[k][1][:NB])
            out[f"auroc_{name}_unseen"] = auroc(hist[k][1][NB:], hist[k][1][:NB])
    return out


@torch.no_grad()
def fit_temperature(model, seqs, device):
    """Temperature scaling: pick the temperature with the lowest loss on validation frames (every frame seen)."""
    nll = np.zeros(len(TEMPS))
    for seq in seqs:
        state, last_t = None, None
        for i in range(len(seq["time"])):
            t = float(seq["time"][i])
            img = seq["img"][i:i + 1].to(device).float().div(255)
            dt = torch.tensor([1.0 if last_t is None else t - last_t], device=device)
            logits, state = model.observe(normalize(img), dt, state)
            last_t = t
            lg, lb = logits[:, :, ::4, ::4], seq["lbl"][i:i + 1, ::4, ::4].to(device).long()
            for k, tt in enumerate(TEMPS):
                nll[k] += F.cross_entropy(lg / tt, lb, reduction="sum").item()
    return float(TEMPS[int(nll.argmin())])


def clean(o):
    """Replace NaN with null so the file is valid JSON."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, float) and o != o:
        return None
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits.json"))
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    index = load_index(a.data)
    splits = load_splits(a.splits, index)
    model, ck = load_model(a.ckpt, device)
    C = ck["n_classes"]
    temp = fit_temperature(model, load_sequences(a.data, index, splits["val"]), device)
    print(f"{ck['kind']} seed {ck['seed']}: temperature {temp}")
    test = load_sequences(a.data, index, splits["test"])
    rows = []
    for ci, cond in enumerate(conditions()):
        queries = ["hold"]
        if has_missing(cond) and model.cell.time_aware:
            queries.append("advance")
        for q in queries:
            r = summarise(run_condition(model, test, cond, ci, device, C, query=q, temp=temp))
            r.update({"cond": cond["name"], "query": q})
            rows.append(r)
            print(f"  {cond['name']:12s} {q:8s} mIoU all {r['miou_all']:.2f}  seen {r['miou_seen']:.2f}  "
                  f"frames processed {100 * r['processed_share']:.0f}%")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(clean({"kind": ck["kind"], "seed": ck["seed"], "temperature": temp, "cfc_impl": ck.get("cfc_impl"),
                         "groups": index["groups"], "size": index["size"], "rows": rows}), f)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
