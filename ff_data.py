"""Datasets: single frames (stage A), short clips (stage B), whole sequences in memory (evaluation)."""
import os, random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def load_frame(data, seq, stem):
    img = np.array(Image.open(os.path.join(data, seq, stem + ".jpg")).convert("RGB"))
    lbl = np.array(Image.open(os.path.join(data, seq, stem + "_lbl.png")))
    return torch.from_numpy(img).permute(2, 0, 1), torch.from_numpy(lbl)     # uint8


def augment(img, lbl):
    """img float (...,3,H,W) in [0,1], lbl (...,H,W). The same change is applied to every frame of a clip."""
    if random.random() < 0.5:
        img, lbl = img.flip(-1), lbl.flip(-1)
    gain = 0.8 + 0.4 * random.random()
    return (img * gain).clamp(0, 1), lbl


class FrameSet(Dataset):
    def __init__(self, data, index, seqs, train):
        self.data, self.train = data, train
        self.items = [(s, stem) for s in seqs for stem, _ in index["seqs"][s]]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, lbl = load_frame(self.data, *self.items[i])
        img, lbl = img.float().div(255), lbl.long()
        if self.train:
            img, lbl = augment(img, lbl)
        return img, lbl


class ClipSet(Dataset):
    """T consecutive labelled frames from one sequence."""

    def __init__(self, data, index, seqs, T, stride, train):
        self.data, self.index, self.T, self.train = data, index, T, train
        self.items = [(s, a) for s in seqs for a in range(0, len(index["seqs"][s]) - T + 1, stride)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        seq, a = self.items[i]
        frames = self.index["seqs"][seq][a:a + self.T]
        pairs = [load_frame(self.data, seq, stem) for stem, _ in frames]
        img = torch.stack([p[0] for p in pairs]).float().div(255)
        lbl = torch.stack([p[1] for p in pairs]).long()
        times = torch.tensor([t for _, t in frames], dtype=torch.float32)
        if self.train:
            img, lbl = augment(img, lbl)
        return img, lbl, times


def load_sequences(data, index, seqs):
    """Whole sequences in memory as uint8, for stateful evaluation in frame order."""
    out = []
    for s in seqs:
        pairs = [load_frame(data, s, stem) for stem, _ in index["seqs"][s]]
        out.append({"name": s, "img": torch.stack([p[0] for p in pairs]), "lbl": torch.stack([p[1] for p in pairs]),
                    "time": [t for _, t in index["seqs"][s]]})
    return out
