"""Shared helpers that need only numpy: index/splits, frame-drop masks, metrics."""
import json, os
import numpy as np

NB = 100          # confidence histogram bins
STALE_BINS = 9    # frames since the last processed frame: 0..7, and 8 = "8 or more"
MODELS = ["perframe", "gru", "grudt", "cfc"]
LABELS = {"perframe": "Per-frame (CNN only)", "gru": "GRU", "grudt": "GRU + elapsed time", "cfc": "CfC + elapsed time"}
TIME_AWARE = {"grudt", "cfc"}


def load_index(data):
    with open(os.path.join(data, "index.json")) as f:
        return json.load(f)


def load_splits(path, index):
    with open(path) as f:
        raw = json.load(f)
    have = set(index["seqs"])
    out = {}
    for k in ("train", "val", "test"):
        seqs = []
        for s in raw[k]:
            if s in have:
                seqs.append(s)
            elif s == "trail" and "trail-1" in have:
                seqs.append("trail-1")
            else:
                print(f"WARNING: sequence '{s}' listed in {k} split was not found in the data")
        if not seqs:
            raise SystemExit(f"No sequences found for split '{k}'. Edit {path}.")
        out[k] = seqs
    used = set(sum(out.values(), []))
    for s in sorted(have - used):
        print(f"WARNING: sequence '{s}' is in the data but in no split; it is not used")
    return out


def make_keep(n, rate, pattern, rng):
    """Boolean mask of frames the model receives. The first frame is always kept."""
    keep = np.zeros(n, bool)
    if rate >= 0.999:
        keep[:] = True
    elif pattern == "regular":
        if abs(rate - 0.75) < 1e-6:
            keep[:] = True
            keep[3::4] = False
        else:
            keep[::int(round(1.0 / rate))] = True
    elif pattern == "random":
        k = max(1, int(round(rate * n)))
        if n > 1 and k > 1:
            keep[rng.choice(np.arange(1, n), size=min(k - 1, n - 1), replace=False)] = True
    elif pattern == "burst":
        # two-state chain: dropped runs average 4 frames, kept runs sized to give the target rate
        mean_drop = 4.0
        mean_keep = max(1.0, mean_drop * rate / (1.0 - rate))
        on = True
        for i in range(n):
            keep[i] = on
            if rng.random() < (1.0 / mean_keep if on else 1.0 / mean_drop):
                on = not on
    else:
        raise ValueError(pattern)
    keep[0] = True
    return keep


def conditions():
    c = [{"name": "full", "rate": 1.0, "pattern": "regular"}]
    for rate in (0.75, 0.5, 0.25):
        for pat in ("regular", "random", "burst"):
            c.append({"name": f"{pat}_{int(rate * 100)}", "rate": rate, "pattern": pat})
    for kind in ("noise", "blur", "block", "glare"):
        for mode in ("feed", "gate"):
            c.append({"name": f"{kind}_{mode}", "rate": 1.0, "pattern": "regular",
                      "corrupt": kind, "frac": 0.3, "mode": mode})
    return c


def has_missing(cond):
    return cond["rate"] < 0.999 or cond.get("mode") == "gate"


# ---------------- metrics from accumulated counts ----------------
def iou_per_class(conf):
    conf = np.asarray(conf, dtype=np.float64)
    tp = np.diag(conf)
    union = conf.sum(0) + conf.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, tp / union, np.nan)


def miou(conf):
    v = iou_per_class(conf)
    return float(np.nanmean(v) * 100.0) if np.any(~np.isnan(v)) else float("nan")


def ece(h_correct, h_wrong):
    hc, hw = np.asarray(h_correct, float), np.asarray(h_wrong, float)
    n = hc + hw
    if n.sum() == 0:
        return float("nan")
    mids = (np.arange(len(n)) + 0.5) / len(n)
    acc = hc / np.maximum(n, 1)
    return float((n / n.sum() * np.abs(acc - mids)).sum() * 100.0)


def auroc(h_correct, h_wrong):
    """Chance that a correct pixel has higher confidence than a wrong pixel (0.5 = useless, 1 = perfect)."""
    hc, hw = np.asarray(h_correct, float), np.asarray(h_wrong, float)
    den = hc.sum() * hw.sum()
    if den == 0:
        return float("nan")
    below = np.cumsum(hw) - hw
    return float((hc * (below + 0.5 * hw)).sum() / den)
