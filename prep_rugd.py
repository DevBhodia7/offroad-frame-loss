"""Convert RUGD to the six-group task at a working resolution.

python prep_rugd.py --frames D:/RUGD/RUGD_frames-with-annotations --ann D:/RUGD/RUGD_annotations \
       --colormap D:/RUGD/RUGD_annotations/RUGD_annotation-colormap.txt --out data
"""
import argparse, json, os, re
import numpy as np
from PIL import Image


def norm_name(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def read_colormap(path, groups):
    want = {norm_name(k): v for k, v in groups["classes"].items()}
    lut = np.full(1 << 24, 255, np.uint8)
    unknown = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 5:
                continue
            name, (r, g, b) = " ".join(p[1:-3]), map(int, p[-3:])
            key = norm_name(name)
            if key not in want:
                unknown.append(name)
                continue
            lut[(r << 16) | (g << 8) | b] = want[key]
    if unknown:
        raise SystemExit(f"Classes in the colormap with no group in groups.json: {unknown}. Add them and rerun.")
    return lut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--colormap", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--width", type=int, default=400)
    ap.add_argument("--groups", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "groups.json"))
    ap.add_argument("--splits", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits.json"))
    a = ap.parse_args()
    if a.height % 16 or a.width % 16:
        raise SystemExit("height and width must be multiples of 16")
    with open(a.groups) as f:
        groups = json.load(f)
    lut = read_colormap(a.colormap, groups)
    index = {"size": [a.height, a.width], "groups": groups["names"], "seqs": {}}
    n_unknown = 0
    for seq in sorted(os.listdir(a.frames)):
        sdir = os.path.join(a.frames, seq)
        if not os.path.isdir(sdir):
            continue
        os.makedirs(os.path.join(a.out, seq), exist_ok=True)
        items = []
        for fn in sorted(os.listdir(sdir)):
            stem, ext = os.path.splitext(fn)
            if ext.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            ann = os.path.join(a.ann, seq, stem + ".png")
            if not os.path.exists(ann):
                continue
            nums = re.findall(r"\d+", stem)
            if not nums:
                continue
            img = Image.open(os.path.join(sdir, fn)).convert("RGB").resize((a.width, a.height), Image.BILINEAR)
            c = np.asarray(Image.open(ann).convert("RGB")).astype(np.uint32)
            lbl = lut[(c[..., 0] << 16) | (c[..., 1] << 8) | c[..., 2]]
            n_unknown += int((lbl == 255).sum())
            lbl[lbl == 255] = 0
            lbl = Image.fromarray(lbl).resize((a.width, a.height), Image.NEAREST)
            img.save(os.path.join(a.out, seq, stem + ".jpg"), quality=95)
            lbl.save(os.path.join(a.out, seq, stem + "_lbl.png"))
            items.append((int(nums[-1]), stem))
        if len(items) < 2:
            continue
        items.sort()
        ns = np.array([n for n, _ in items])
        step = float(np.median(np.diff(ns))) or 1.0          # labelled every `step` video frames
        index["seqs"][seq] = [[stem, float((n - ns[0]) / step)] for n, stem in items]
        print(f"{seq:12s} {len(items):5d} frames, labelled every {step:g} video frames")
    with open(os.path.join(a.out, "index.json"), "w") as f:
        json.dump(index, f)
    total = sum(len(v) for v in index["seqs"].values())
    print(f"total {total} frames in {len(index['seqs'])} sequences; {n_unknown} pixels had an unknown colour (set to background)")
    if os.path.exists(a.splits):
        with open(a.splits) as f:
            sp = json.load(f)
        for k in ("train", "val", "test"):
            n = sum(len(index["seqs"].get(s, [])) for s in sp[k])
            print(f"  {k:5s}: {n:5d} frames ({100.0 * n / max(total, 1):.1f}%)")


if __name__ == "__main__":
    main()
