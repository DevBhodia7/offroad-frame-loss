"""Side-by-side demo: what each model sees and predicts while frames are damaged or lost.

Runs one RUGD test sequence through the trained models with a scripted pattern
(clean frames, then noisy frames fed in, then lost frames, then clean again) and
writes an animated GIF plus a still contact sheet. Every model gets the same frames.

Examples
  python demo_video.py --data data --runs runs
  python demo_video.py --data data --runs runs --device cpu --frames 90 --seq creek
"""
import argparse, json, os
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from ff_common import load_index, load_splits
from ff_data import load_frame
from ff_models import normalize, corrupt
from evaluate import load_model

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"perframe": "Per-frame (no memory)", "gru": "GRU", "grudt": "GRU + elapsed time", "cfc": "CfC + elapsed time"}
# background, smooth, rough, bumpy, forbidden, obstacle
COLOURS = np.array([[169, 199, 232], [46, 125, 50], [242, 193, 78], [224, 123, 57], [198, 40, 40], [74, 74, 74]], np.uint8)
GROUPS = ["background", "smooth", "rough", "bumpy", "forbidden", "obstacle"]
CYCLE = ["ok"] * 5 + ["noisy"] * 3 + ["lost"] * 4 + ["ok"] * 3     # 15-frame story, repeated


def colourise(lbl):
    lbl = np.asarray(lbl)
    out = np.zeros(lbl.shape + (3,), np.uint8)
    good = lbl < len(COLOURS)
    out[good] = COLOURS[lbl[good]]
    return out


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=["perframe", "grudt", "cfc"])
    ap.add_argument("--splits", default=os.path.join(HERE, "splits.json"))
    ap.add_argument("--seq", default=None, help="test sequence name; default: the first test sequence")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--scale", type=float, default=0.6)
    ap.add_argument("--ms", type=int, default=350, help="milliseconds per GIF frame")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    index = load_index(a.data)
    splits = load_splits(a.splits, index)
    seq = a.seq or splits["test"][0]
    if seq not in index["seqs"]:
        raise SystemExit(f"sequence '{seq}' not found; test sequences are {splits['test']}")
    items = index["seqs"][seq][a.start:a.start + a.frames]
    if not items:
        raise SystemExit("no frames in that window")
    print(f"sequence {seq}: {len(items)} frames from {a.start}, device {a.device}")

    models = {}
    for m in a.models:
        ck = os.path.join(a.runs, f"{m}_s{a.seed}.pt")
        if not os.path.exists(ck):
            print(f"skipping {m}: {ck} not found")
            continue
        models[m], _ = load_model(ck, a.device)
    if not models:
        raise SystemExit("no trained models found")

    status = [CYCLE[i % len(CYCLE)] for i in range(len(items))]
    status[0] = "ok"
    g = torch.Generator().manual_seed(1234)
    states = {m: None for m in models}
    last_t = None
    last_shown = None
    rows, totals = [], {m: [0, 0] for m in models}

    with torch.no_grad():
        for i, (stem, t) in enumerate(items):
            img_u8, lbl = load_frame(a.data, seq, stem)
            img = img_u8.unsqueeze(0).to(a.device).float().div(255)
            st = status[i]
            if st == "noisy":
                img = corrupt(img, "noise", g)
            preds = {}
            for m, model in models.items():
                if st == "lost":
                    dt = torch.tensor([t - last_t], device=a.device)
                    logits = model.missing(dt, states[m], advance=False)
                else:
                    dt = torch.tensor([1.0 if last_t is None else t - last_t], device=a.device)
                    logits, states[m] = model.observe(normalize(img), dt, states[m])
                preds[m] = logits.argmax(1)[0].cpu().numpy()
            if st != "lost":
                last_t = t
                last_shown = (img[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            lbl_np = lbl.numpy()
            valid = lbl_np < len(COLOURS)
            acc = {}
            for m, p in preds.items():
                hit = int((p[valid] == lbl_np[valid]).sum())
                totals[m][0] += hit
                totals[m][1] += int(valid.sum())
                acc[m] = 100.0 * hit / max(1, int(valid.sum()))
            if st == "lost":
                cam = (last_shown * 0.35).astype(np.uint8)
            else:
                cam = last_shown
            rows.append((st, cam, colourise(lbl_np), {m: colourise(p) for m, p in preds.items()}, acc))

    # ---- draw ----
    h0, w0 = rows[0][1].shape[:2]
    pw, ph = int(w0 * a.scale), int(h0 * a.scale)
    pad, top, bottom = 10, 46, 40
    panels = 2 + len(models)
    W = pad + panels * (pw + pad)
    H = top + ph + bottom + 34
    f_head, f_small, f_big = font(18), font(15), font(26)
    titles = ["What the model receives", "True terrain"] + [NAMES[m] for m in models]
    tag = {"ok": ("clean frame", (46, 125, 50)), "noisy": ("NOISY frame fed in", (194, 65, 12)),
           "lost": ("FRAME LOST", (198, 40, 40))}
    frames = []
    for k, (st, cam, gt, pr, acc) in enumerate(rows):
        im = Image.new("RGB", (W, H), (247, 245, 240))
        d = ImageDraw.Draw(im)
        tiles = [cam, gt] + [pr[m] for m in models]
        for j, tile in enumerate(tiles):
            x = pad + j * (pw + pad)
            d.text((x, 14), titles[j], fill=(31, 41, 51), font=f_head)
            im.paste(Image.fromarray(tile).resize((pw, ph), Image.NEAREST if j else Image.BILINEAR), (x, top))
            if j >= 2:
                m = list(models)[j - 2]
                d.text((x, top + ph + 8), f"pixels correct: {acc[m]:.0f}%", fill=(61, 71, 83), font=f_small)
        text, col = tag[st]
        d.text((pad + 8, top + 8), text, fill=col if st != "lost" else (255, 255, 255), font=f_big,
               stroke_width=3, stroke_fill=(255, 255, 255) if st != "lost" else (0, 0, 0))
        x = pad
        for gi, name in enumerate(GROUPS):
            d.rectangle([x, H - 26, x + 16, H - 10], fill=tuple(int(v) for v in COLOURS[gi]))
            d.text((x + 22, H - 28), name, fill=(61, 71, 83), font=f_small)
            x += 22 + int(d.textlength(name, font=f_small)) + 18
        d.text((W - 260, H - 28), f"{seq}  frame {a.start + k}", fill=(107, 114, 128), font=f_small)
        frames.append(im)

    out = a.out or os.path.join(a.runs, "figures")
    os.makedirs(out, exist_ok=True)
    gif = os.path.join(out, f"demo_{seq}_s{a.seed}.gif")
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=a.ms, loop=0, optimize=True)
    # still: one clean, one noisy, one late lost frame from the first full cycle
    pick = [i for i in range(min(len(rows), len(CYCLE))) if i in (4, 7, 11)]
    if pick:
        sheet = Image.new("RGB", (W, H * len(pick)), (247, 245, 240))
        for r, i in enumerate(pick):
            sheet.paste(frames[i], (0, r * H))
        sheet.save(os.path.join(out, f"demo_{seq}_s{a.seed}_still.png"))
    print(f"wrote {gif}")
    print("pixels correct over the whole clip:")
    for m, (hit, n) in totals.items():
        print(f"  {NAMES[m]:24s} {100.0 * hit / max(1, n):.1f}%")
    with open(os.path.join(out, f"demo_{seq}_s{a.seed}.json"), "w") as fh:
        json.dump({"seq": seq, "start": a.start, "frames": len(rows), "pattern": CYCLE,
                   "pixel_accuracy": {m: 100.0 * h / max(1, n) for m, (h, n) in totals.items()}}, fh, indent=1)


if __name__ == "__main__":
    main()
