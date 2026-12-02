"""Shared pieces: preprocessing, dataset, charset encoding, CRNN model, metrics."""
import csv
import os

import editdistance
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset

IMG_H, IMG_W = 64, 256


# ---------- preprocessing ----------
def preprocess(img: Image.Image) -> torch.Tensor:
    """PIL image -> normalized 1xHxW float tensor."""
    img = img.convert("L").resize((IMG_W, IMG_H), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
    return ((x - 0.5) / 0.5).unsqueeze(0)


# ---------- labels ----------
def read_labels(data_dir):
    with open(os.path.join(data_dir, "labels.csv"), encoding="utf-8") as f:
        return [(os.path.join(data_dir, r["path"]), r["label"]) for r in csv.DictReader(f)]


class Charset:
    """Index 0 is the CTC blank; characters start at 1."""

    def __init__(self, chars: str):
        self.chars = chars
        self.idx = {c: i + 1 for i, c in enumerate(chars)}

    @property
    def num_classes(self):
        return len(self.chars) + 1

    def encode(self, text):
        return [self.idx[c] for c in text if c in self.idx]

    def decode_greedy(self, log_probs: torch.Tensor):
        """log_probs: (T, B, C) -> list of strings. Collapse repeats, drop blanks."""
        best = log_probs.argmax(2).transpose(0, 1).cpu().numpy()
        out = []
        for seq in best:
            chars, prev = [], 0
            for k in seq:
                if k != prev and k != 0:
                    chars.append(self.chars[k - 1])
                prev = k
            out.append("".join(chars))
        return out


class CaptchaDataset(Dataset):
    def __init__(self, data_dir, charset: Charset):
        self.items = read_labels(data_dir)
        self.charset = charset

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        with Image.open(path) as img:
            x = preprocess(img)
        return x, torch.tensor(self.charset.encode(label), dtype=torch.long), label


def collate(batch):
    xs, ys, labels = zip(*batch)
    lengths = torch.tensor([len(y) for y in ys], dtype=torch.long)
    return torch.stack(xs), torch.cat(ys), lengths, list(labels)


# ---------- model ----------
def conv_block(cin, cout):
    return [nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]


class CRNN(nn.Module):
    """CNN feature extractor -> BiLSTM sequence model -> per-timestep class scores (for CTC)."""

    def __init__(self, num_classes, hidden=256):
        super().__init__()
        self.cnn = nn.Sequential(
            *conv_block(1, 64), nn.MaxPool2d(2, 2),                          # 32 x 128
            *conv_block(64, 128), nn.MaxPool2d(2, 2),                        # 16 x 64
            *conv_block(128, 256), *conv_block(256, 256), nn.MaxPool2d((2, 1)),  # 8 x 64
            *conv_block(256, 512), *conv_block(512, 512), nn.MaxPool2d((2, 1)),  # 4 x 64
            nn.AdaptiveAvgPool2d((1, None)),                                 # 1 x 64
            nn.Dropout(0.2),
        )
        self.rnn = nn.LSTM(512, hidden, num_layers=2, bidirectional=True, dropout=0.2)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x):
        f = self.cnn(x).squeeze(2)        # (B, 512, T)
        f = f.permute(2, 0, 1)            # (T, B, 512)
        f, _ = self.rnn(f)
        return self.fc(f).log_softmax(2)  # (T, B, C)


# ---------- metrics ----------
def score(preds, labels):
    """Returns (full-sequence accuracy, character error rate)."""
    correct = sum(p == t for p, t in zip(preds, labels))
    errs = sum(editdistance.eval(p, t) for p, t in zip(preds, labels))
    chars = sum(len(t) for t in labels)
    return correct / max(1, len(labels)), errs / max(1, chars)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_crnn(checkpoint, device):
    ck = torch.load(checkpoint, map_location="cpu")
    charset = Charset(ck["charset"])
    model = CRNN(charset.num_classes)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), charset
