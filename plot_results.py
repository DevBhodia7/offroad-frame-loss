"""Turn the result files into the paper's figures, a summary table and a check of the three targets.

python plot_results.py --results runs/results --out runs/figures
"""
import argparse, csv, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ff_common import MODELS, LABELS, TIME_AWARE, STALE_BINS, miou

INK, MID, ACC = "#1F2933", "#6B7280", "#C2410C"
STYLE = {"perframe": dict(color=MID, ls=":", marker="o"), "gru": dict(color=INK, ls="-.", marker="^"),
         "grudt": dict(color=INK, ls="-", marker="D"), "cfc": dict(color=ACC, ls="--", marker="s", mfc="white", mew=1.4)}
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})


def load(results):
    runs = {}
    for fn in sorted(glob.glob(os.path.join(results, "*.json"))):
        with open(fn) as f:
            r = json.load(f)
        runs.setdefault(r["kind"], {})[r["seed"]] = {(x["cond"], x["query"]): x for x in r["rows"]}
    if not runs:
        raise SystemExit(f"no result files in {results}")
    return runs


def pick(rows, kind, cond, query=None):
    """Row for a condition. Time-aware models are shown with their state advanced over missing frames."""
    if query is None:
        query = "advance" if (kind in TIME_AWARE and (cond, "advance") in rows) else "hold"
    return rows.get((cond, query))


def stat(runs, kind, cond, key, query=None):
    vals = [pick(rows, kind, cond, query) for rows in runs.get(kind, {}).values()]
    vals = [v[key] for v in vals if v is not None and v.get(key) is not None]
    return (float(np.mean(vals)), float(np.std(vals)), len(vals)) if vals else (float("nan"), 0.0, 0)


def fig_budget(runs, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.7), sharey=True)
    for ax, pat in zip(axes, ("regular", "random", "burst")):
        for kind in MODELS:
            if kind not in runs:
                continue
            pts = [stat(runs, kind, "full" if r == 100 else f"{pat}_{r}", "miou_all") for r in (100, 75, 50, 25)]
            ax.errorbar([100, 75, 50, 25], [p[0] for p in pts], yerr=[p[1] for p in pts], lw=1.5, ms=4.5,
                        capsize=2, label=LABELS[kind], **STYLE[kind])
        ax.set_xlim(106, 19)
        ax.set_xticks([100, 75, 50, 25])
        ax.set_title(f"{pat.capitalize()} removal", fontsize=8)
        ax.set_xlabel("Frames processed (% of labelled frames)")
        ax.grid(axis="y", lw=0.3, color="#D5D9DE")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("mIoU on all test frames (%)")
    hs, ls = axes[0].get_legend_handles_labels()
    fig.legend(hs, ls, frameon=False, fontsize=7, loc="upper center", ncol=4)
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(out, "fig_budget.png"), dpi=300)
    plt.close(fig)


def fig_stale(runs, out):
    """Accuracy against the number of labelled frames since the model last saw the ground."""
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    conds = [f"{p}_{r}" for p in ("regular", "random", "burst") for r in (75, 50, 25)]
    for kind in MODELS:
        per_seed = []
        for rows in runs.get(kind, {}).values():
            tot = np.zeros((STALE_BINS, 1, 1))
            for c in conds:
                row = pick(rows, kind, c)
                if row is not None:
                    tot = tot + np.array(row["conf_by_stale"], dtype=np.float64)
            if tot.ndim == 3 and tot.shape[1] > 1:
                per_seed.append([miou(tot[s]) if tot[s].sum() > 0 else np.nan for s in range(STALE_BINS)])
        if per_seed:
            a = np.array(per_seed)
            ax.errorbar(range(STALE_BINS), np.nanmean(a, 0), yerr=np.nanstd(a, 0), lw=1.5, ms=4.5, capsize=2,
                        label=LABELS[kind], **STYLE[kind])
    ax.set_xticks(range(STALE_BINS))
    ax.set_xticklabels([str(s) for s in range(STALE_BINS - 1)] + [f"{STALE_BINS - 1}+"])
    ax.set_xlabel("Labelled frames since the last processed frame")
    ax.set_ylabel("mIoU (%)")
    ax.grid(axis="y", lw=0.3, color="#D5D9DE")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(out, "fig_gap_length.png"), dpi=300)
    plt.close(fig)


def fig_faults(runs, out):
    kinds = [k for k in MODELS if k in runs]
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.6), sharey=True)
    for ax, fault in zip(axes, ("noise", "blur", "block", "glare")):
        x = np.arange(len(kinds))
        for j, (mode, hatch) in enumerate((("feed", None), ("gate", "///"))):
            pts = [stat(runs, k, f"{fault}_{mode}", "miou_all") for k in kinds]
            ax.bar(x + (j - 0.5) * 0.38, [p[0] for p in pts], 0.36, yerr=[p[1] for p in pts], capsize=2,
                   color=[STYLE[k]["color"] for k in kinds] if j == 0 else "white",
                   edgecolor=[STYLE[k]["color"] for k in kinds], hatch=hatch, lw=0.8,
                   )
        ax.set_xticks(x)
        ax.set_xticklabels([{"perframe": "Per-\nframe", "gru": "GRU", "grudt": "GRU\n+time", "cfc": "CfC\n+time"}[k] for k in kinds], fontsize=7)
        ax.set_title({"noise": "Grainy", "blur": "Blurry", "block": "Blocked", "glare": "Sun glare"}[fault], fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("mIoU on all test frames (%)")
    from matplotlib.patches import Patch
    fig.legend([Patch(fc=INK, ec=INK), Patch(fc="white", ec=INK, hatch="///")],
               ["bad frames fed to the model", "bad frames dropped at the gate"],
               frameon=False, fontsize=7, loc="upper center", ncol=2)
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(out, "fig_faults.png"), dpi=300)
    plt.close(fig)


def table(runs, out):
    conds = sorted({c for k in runs.values() for rows in k.values() for c, _ in rows})
    keys = ["miou_all", "miou_seen", "miou_unseen", "ece_raw", "ece_cal", "auroc_raw", "auroc_cal",
            "auroc_raw_unseen", "auroc_cal_unseen", "processed_share", "ms_per_processed_frame"]
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "condition", "query", "seeds"] + [f"{k}_{s}" for k in keys for s in ("mean", "std")])
        for kind in MODELS:
            for c in conds:
                for q in ("hold", "advance"):
                    st = [stat(runs, kind, c, k, q) for k in keys]
                    if st[0][2] == 0:
                        continue
                    w.writerow([kind, c, q, st[0][2]] + [f"{v:.4f}" for s in st for v in s[:2]])


def targets(runs, out):
    L = ["Targets from the paper, checked against the test results (mean over seeds, mIoU in points)", ""]
    full = stat(runs, "cfc", "full", "miou_all")[0]
    for pat in ("regular", "random", "burst"):
        c50 = stat(runs, "cfc", f"{pat}_50", "miou_all")[0]
        g50 = stat(runs, "grudt", f"{pat}_50", "miou_all")[0]
        L.append(f"[{pat}] Target 1: CfC full rate {full:.2f}, at 50% {c50:.2f}, drop {full - c50:.2f} "
                 f"(target: 2 or less) -> {'MET' if full - c50 <= 2 else 'NOT MET'}")
        L.append(f"[{pat}] Target 2: CfC {c50:.2f} against GRU+time {g50:.2f}, gap {c50 - g50:+.2f} "
                 f"(target: +3 or more) -> {'MET' if c50 - g50 >= 3 else 'NOT MET'}")
    L.append("")
    for kind in MODELS:
        if kind not in runs:
            continue
        r = [stat(runs, kind, "regular_50", k)[0] for k in ("ece_raw", "ece_cal", "auroc_raw", "auroc_cal")]
        L.append(f"Target 3 [{LABELS[kind]}, 50% regular]: calibration error {r[0]:.2f} -> {r[1]:.2f} (lower is better); "
                 f"error detection AUROC {r[2]:.3f} -> {r[3]:.3f} (higher is better)")
    L += ["", "Seeds per model: " + ", ".join(f"{k}={len(v)}" for k, v in runs.items()),
          "With fewer than 3 seeds, treat differences of a point or two as noise."]
    with open(os.path.join(out, "targets.txt"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="runs/results")
    ap.add_argument("--out", default="runs/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load(a.results)
    fig_budget(runs, a.out)
    fig_stale(runs, a.out)
    fig_faults(runs, a.out)
    table(runs, a.out)
    targets(runs, a.out)
    print("figures and tables written to", a.out)


if __name__ == "__main__":
    main()
