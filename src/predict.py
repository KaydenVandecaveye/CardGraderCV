"""Predict a PSA grade from a front and a back photo of a card.

    python src/predict.py front.jpg back.jpg                      # best run in runs/
    python src/predict.py front.jpg back.jpg --checkpoint best.pt
    python src/predict.py front.jpg back.jpg --save out/          # also save crops + outlines

Photo -> find and flatten the card (photo_crops.py) -> the same 10 crops as training
(card_crops.py) -> the training Dataset's own transforms -> GradeNet. The crops go through
CardGradeDataset on purpose: whatever preprocessing the model was trained with is what it
gets here.
"""

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

from card_crops import SIDES, corner_crops
from grade_data import CardGradeDataset
from grade_model import GradeNet, confidence, grade_probs
from photo_crops import CardNotFound, draw_outline, flatten_card
from train_grade import pick_device

register_heif_opener()                   # iPhone .heic photos
RUNS = Path(__file__).resolve().parents[1] / "runs"


@dataclass
class Prediction:
    grade: int               # predicted PSA grade, 1-10
    probs: list              # probability of each grade, 1 first
    expected: float          # probability-weighted average grade
    confidence: float        # probability of exactly the predicted grade
    within_one: float        # probability that the true grade is within one of it
    cards: dict              # side -> flattened 630x880 card (BGR)
    outlines: dict           # side -> photo with the detected card outlined (BGR)
    warnings: list           # photo problems worth telling the user about


def load_photo(path):
    """Read a photo as BGR, applying the phone's rotation tag."""
    try:
        with Image.open(path) as im:
            return cv2.cvtColor(np.array(ImageOps.exif_transpose(im).convert("RGB")), cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError(f"Can't read {Path(path).name} as an image.") from e


def best_checkpoint(runs=RUNS):
    """best.pt of the run with the lowest validation MAE (how train_grade.py picks its best
    epoch). Only runs from the current train_grade.py count: older ones are a different model."""
    scored = []
    for metrics in Path(runs).glob("*/metrics.json"):
        ckpt = metrics.parent / "best.pt"
        val = json.loads(metrics.read_text()).get("val_after_T")
        if ckpt.exists() and val:
            scored.append((val["mae"], ckpt))
    if not scored:
        raise FileNotFoundError(f"No model from the current src/train_grade.py in {runs}. Train one, or "
                                "pass --checkpoint path/to/best.pt")
    return min(scored)[1]


class CardGrader:
    """Loads a trained model once, then grades any number of cards."""

    def __init__(self, checkpoint=None, device="auto"):
        self.checkpoint = Path(checkpoint) if checkpoint else best_checkpoint()
        self.device = pick_device(device)
        ckpt = torch.load(self.checkpoint, map_location="cpu")
        self.model = GradeNet(pretrained=False)
        try:
            self.model.load_state_dict(ckpt["model"])
        except RuntimeError as e:
            raise RuntimeError(f"{self.checkpoint} was trained with a different GradeNet than the one in "
                               "src/grade_model.py. Use a checkpoint that matches this code.") from e
        self.model.to(self.device).eval()
        self.temperature = float(ckpt.get("temperature", 1.0))   # fitted on val by train_grade.py

    @torch.no_grad()
    def grade_crops(self, processed_dir, folder):
        """Grade one folder of crops in the training layout. Decoding uses grade_model's own
        functions, so it stays the same as in training and evaluation."""
        ds = CardGradeDataset([{"folder": folder, "grade": 1}], processed_dir, train=False)
        *inputs, _ = ds[0]                                # the label is a placeholder
        logits = self.model(*(x[None].to(self.device) for x in inputs)).float().cpu()
        c = confidence(logits, self.temperature)
        return dict(grade=int(c["pred"][0]), probs=grade_probs(logits, self.temperature)[0].tolist(),
                    expected=float(c["expected"][0]), confidence=float(c["p_exact"][0]),
                    within_one=float(c["p_within1"][0]))

    def grade(self, front, back):
        """Grade a card from its front and back photos (BGR arrays).
        Raises CardNotFound, naming every photo that needs retaking."""
        photos, flat, problems = dict(zip(SIDES, (front, back))), {}, []
        for side, img in photos.items():
            try:
                flat[side] = flatten_card(img, side)
            except CardNotFound as e:
                problems.append(str(e))
        if problems:
            raise CardNotFound("\n".join(problems))

        with tempfile.TemporaryDirectory() as tmp:
            save_crops({s: f.card for s, f in flat.items()}, Path(tmp) / "card")
            scores = self.grade_crops(tmp, "card")
        return Prediction(
            **scores,
            cards={s: f.card for s, f in flat.items()},
            outlines={s: draw_outline(photos[s], f.quad) for s, f in flat.items()},
            warnings=[w for f in flat.values() for w in f.warnings])


def save_crops(cards, out_dir):
    """Write the 10 crops with the same names and JPEG settings as card_crops.process_listing."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for side, card in cards.items():
        cv2.imwrite(str(out_dir / f"{side}_card.jpg"), card)
        for name, crop in corner_crops(card).items():
            cv2.imwrite(str(out_dir / f"{side}_{name}.jpg"), crop)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("front")
    p.add_argument("back")
    p.add_argument("--checkpoint", help="trained best.pt (default: lowest validation MAE in runs/)")
    p.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    p.add_argument("--save", help="folder for the crops and the photos with the card outlined")
    args = p.parse_args()
    try:
        photos = [load_photo(args.front), load_photo(args.back)]
        grader = CardGrader(args.checkpoint, args.device)
        result = grader.grade(*photos)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        sys.exit(str(e))

    print(f"Predicted grade: PSA {result.grade}  ({result.confidence:.0%} sure, "
          f"{result.within_one:.0%} within one grade)")
    print("Highest probabilities: " + ", ".join(f"PSA {g} {result.probs[g - 1]:.0%}" for g in
                                      sorted(range(1, len(result.probs) + 1), key=lambda g: -result.probs[g - 1])[:3]))
    for w in result.warnings:
        print(f"Note: {w}")
    if args.save:
        save_crops(result.cards, args.save)
        for side, img in result.outlines.items():
            cv2.imwrite(str(Path(args.save) / f"{side}_outline.jpg"), img)
        print(f"Saved crops and outlines to {args.save}")


if __name__ == "__main__":
    main()
