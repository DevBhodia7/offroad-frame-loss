"""Two-minute check that everything runs, on tiny made-up data. Run this before the real thing.
The numbers it prints mean nothing; only "SMOKE TEST PASSED" matters.

python smoke_test.py            (add --prep_only to test just the data preparation)
"""
import json, os, shutil, subprocess, sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "smoke")
CLASSES = ["void", "dirt", "sand", "grass", "tree", "pole", "water", "sky", "vehicle", "container/generic-object",
           "asphalt", "gravel", "building", "mulch", "rock-bed", "log", "bicycle", "person", "fence", "bush", "sign",
           "rock", "bridge", "concrete", "picnic-table"]


def colour(i):
    return ((37 * i + 20) % 256, (91 * i + 60) % 256, (151 * i + 100) % 256)


def make_raw():
    shutil.rmtree(ROOT, ignore_errors=True)
    raw = os.path.join(ROOT, "raw")
    os.makedirs(os.path.join(raw, "ann"), exist_ok=True)
    with open(os.path.join(raw, "ann", "colormap.txt"), "w") as f:
        for i, n in enumerate(CLASSES):
            f.write(f"{i} {n} {' '.join(map(str, colour(i)))}\n")
    rng = np.random.default_rng(0)
    for seq, n in (("s-train", 40), ("s-val", 16), ("s-test", 24)):
        for d in ("frames", "ann"):
            os.makedirs(os.path.join(raw, d, seq), exist_ok=True)
        for k in range(n):
            lab = np.full((96, 128), 7, np.uint8)                       # sky
            lab[30:55] = 4                                              # trees
            lab[55:] = 11                                               # gravel
            x0 = (10 + 4 * k) % 100
            lab[60:, x0:x0 + 28] = 10                                   # asphalt strip that moves
            lab[70:84, (90 - 3 * k) % 110:(90 - 3 * k) % 110 + 12] = 21  # a rock that moves
            col = np.array([colour(i) for i in range(len(CLASSES))], np.uint8)[lab]
            img = np.clip(col.astype(np.int16) + rng.integers(-25, 25, col.shape), 0, 255).astype(np.uint8)
            name = f"{seq}_{1 + 5 * k:05d}.png"
            Image.fromarray(img).save(os.path.join(raw, "frames", seq, name))
            Image.fromarray(col).save(os.path.join(raw, "ann", seq, name))
    with open(os.path.join(ROOT, "splits.json"), "w") as f:
        json.dump({"train": ["s-train"], "val": ["s-val"], "test": ["s-test"]}, f)
    return raw


def run(cmd):
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.run([sys.executable] + cmd, check=True, cwd=HERE)


def main():
    raw = make_raw()
    data, splits = os.path.join(ROOT, "data"), os.path.join(ROOT, "splits.json")
    run(["prep_rugd.py", "--frames", os.path.join(raw, "frames"), "--ann", os.path.join(raw, "ann"),
         "--colormap", os.path.join(raw, "ann", "colormap.txt"), "--out", data, "--height", "96", "--width", "128",
         "--splits", splits])
    assert os.path.exists(os.path.join(data, "index.json"))
    if "--prep_only" in sys.argv:
        print("\nPREP PASSED")
        return
    run(["run_all.py", "--data", data, "--out", os.path.join(ROOT, "runs"), "--seeds", "0", "--epochsA", "2",
         "--epochsB", "1", "--bs", "4", "--clip_bs", "2", "--clip", "6", "--dim", "16", "--workers", "0",
         "--splits", splits, "--no_pretrained"])
    for fn in ("fig_budget.png", "fig_gap_length.png", "fig_faults.png", "summary.csv", "targets.txt"):
        assert os.path.exists(os.path.join(ROOT, "runs", "figures", fn)), fn
    print("\nSMOKE TEST PASSED (the numbers above come from made-up data and mean nothing)")


if __name__ == "__main__":
    main()
