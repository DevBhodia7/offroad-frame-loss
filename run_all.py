"""Run the whole study: per seed, stage A, then stage B and evaluation for each model; then the figures.
Finished steps are skipped, so the script can be restarted after an interruption.

python run_all.py --data data --seeds 0 1 2
"""
import argparse, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run([sys.executable] + cmd, check=True, cwd=HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=["perframe", "gru", "grudt", "cfc"])
    ap.add_argument("--epochsA", type=int, default=40)
    ap.add_argument("--epochsB", type=int, default=15)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--clip_bs", type=int, default=4)
    ap.add_argument("--clip", type=int, default=8)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--splits", default=os.path.join(HERE, "splits.json"))
    ap.add_argument("--no_pretrained", action="store_true")
    a = ap.parse_args()
    data, out = os.path.abspath(a.data), os.path.abspath(a.out)
    common = ["--data", data, "--out", out, "--splits", os.path.abspath(a.splits), "--workers", str(a.workers)]
    for seed in a.seeds:
        if not os.path.exists(os.path.join(out, f"A_s{seed}.pt")):
            run(["train.py", "--stage", "A", "--seed", str(seed), "--epochs", str(a.epochsA), "--bs", str(a.bs),
                 "--dim", str(a.dim)] + common + (["--no_pretrained"] if a.no_pretrained else []))
        for m in a.models:
            ck = os.path.join(out, f"{m}_s{seed}.pt")
            if not os.path.exists(ck):
                run(["train.py", "--stage", "B", "--model", m, "--seed", str(seed), "--epochs", str(a.epochsB),
                     "--clip", str(a.clip), "--clip_bs", str(a.clip_bs)] + common)
            res = os.path.join(out, "results", f"{m}_s{seed}.json")
            if not os.path.exists(res):
                run(["evaluate.py", "--data", data, "--ckpt", ck, "--out", res, "--splits", os.path.abspath(a.splits)])
    run(["plot_results.py", "--results", os.path.join(out, "results"), "--out", os.path.join(out, "figures")])


if __name__ == "__main__":
    main()
