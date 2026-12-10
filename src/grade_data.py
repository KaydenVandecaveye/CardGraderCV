"""Labels, train/val/test splits and the PyTorch dataset for grade prediction.

Each sample is one listing: 8 corner crops (front tl/tr/br/bl, back tl/tr/br/bl) and the
2 flattened card images (front, back) written by card_crops.py, plus its PSA grade.
"""

import csv
import random
import re
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

NUM_CLASSES = 10                     # PSA grades 1..10 -> labels 0..9
CORNER_SIZE = 224
CARD_SIZE = (320, 224)               # (H, W), keeps the 88:63 card ratio
SIDES = ("front", "back")
CORNERS = ("tl", "tr", "br", "bl")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

GRADE_RE = re.compile(r"_PSA_(\d+)(?:_([A-Z]{2}))?_\d+$")


def parse_grade(folder):
    """PSA grade (1..10) from a listing folder name, or None to drop the listing.

    Dropped: qualified grades (e.g. PSA_8_OC), half grades (written without the decimal,
    e.g. PSA_85 for 8.5) and anything that doesn't look like a PSA grade."""
    m = GRADE_RE.search(folder)
    if not m or m.group(2):
        return None
    g = int(m.group(1))
    return g if 1 <= g <= 10 else None


def build_index(data_root):
    """One dict per usable listing: {folder, grade, cert}. Needs both sides cropped ok."""
    data_root = Path(data_root)
    with open(data_root / "updated_cert_results.csv", newline="", encoding="utf-8") as f:
        certs = {r["folder"]: r["cert"] for r in csv.DictReader(f)}
    index = []
    with open(data_root / "crop_results.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["front_status"] != "ok" or r["back_status"] != "ok":
                continue
            grade = parse_grade(r["folder"])
            if grade is None:
                continue
            index.append({"folder": r["folder"], "grade": grade,
                          "cert": certs.get(r["folder"]) or r["folder"]})
    return index


def make_splits(index, seed=0, fractions=(0.70, 0.15, 0.15)):
    """Assign each listing to train/val/test, stratified by grade and grouped by cert
    (listings that share a cert are the same physical card and stay together)."""
    groups = defaultdict(list)
    for row in index:
        groups[row["cert"]].append(row)
    by_grade = defaultdict(list)
    for cert, rows in groups.items():
        by_grade[rows[0]["grade"]].append(cert)

    rng = random.Random(seed)
    split_of = {}
    for grade in sorted(by_grade):
        certs = sorted(by_grade[grade])
        rng.shuffle(certs)
        n = len(certs)
        n_val = max(1, round(n * fractions[1]))
        n_test = max(1, round(n * fractions[2]))
        for i, cert in enumerate(certs):
            split_of[cert] = "val" if i < n_val else "test" if i < n_val + n_test else "train"
    return [{**row, "split": split_of[row["cert"]]} for row in index]


def load_splits(data_root, seed=0):
    """Read data/splits.csv if present, otherwise build it from the CSVs and save it."""
    path = Path(data_root) / "splits.csv"
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            return [{**r, "grade": int(r["grade"])} for r in csv.DictReader(f)]
    rows = make_splits(build_index(data_root), seed=seed)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["folder", "grade", "cert", "split"])
        w.writeheader()
        w.writerows(rows)
    return rows


def _to_top_left(img, corner):
    """Mirror a corner crop so every corner looks like a top-left corner."""
    if corner in ("tr", "br"):
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if corner in ("bl", "br"):
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    return img


class RandomTranspose(torch.nn.Module):
    """Flip across the main diagonal: a top-left corner stays a top-left corner."""

    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        return x.transpose(-1, -2) if torch.rand(()) < self.p else x


class CardGradeDataset(Dataset):
    def __init__(self, rows, processed_dir, train=False, augment=True):
        self.rows = rows
        self.dir = Path(processed_dir)
        aug = train and augment
        to_tensor = [T.ToImage(), T.ToDtype(torch.float32, scale=True)]
        jitter = [T.ColorJitter(0.2, 0.2, 0.15, 0.02)] if aug else []
        affine = [T.RandomAffine(degrees=3, scale=(0.95, 1.05))] if aug else []
        norm = [T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
        self.corner_tf = T.Compose(
            to_tensor + [T.Resize((CORNER_SIZE, CORNER_SIZE), antialias=True)]
            + jitter + affine + ([RandomTranspose()] if aug else []) + norm)
        self.card_tf = T.Compose(
            to_tensor + [T.Resize(CARD_SIZE, antialias=True)] + jitter + affine + norm)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        d = self.dir / row["folder"]
        corners = [self.corner_tf(_to_top_left(Image.open(d / f"{s}_{c}.jpg").convert("RGB"), c))
                   for s in SIDES for c in CORNERS]
        cards = [self.card_tf(Image.open(d / f"{s}_card.jpg").convert("RGB")) for s in SIDES]
        return torch.stack(corners), torch.stack(cards), row["grade"] - 1
