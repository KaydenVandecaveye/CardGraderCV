### About

This repo contains the data collection and model development for a Pokemon card grade predictor using computer vision.

### Getting Started

- For data collection, generate the necessary APP, DEV, and CERT IDs from eBay developer program and place them in a .env file at the project root.
- For dependencies, create a venv in the project root and run `pip install -r requirements.txt`. This includes OpenCV for cropping and PyTorch for training.
- Googles Tesseract OCR engine is used for cert # extraction and will need to be installed to filter out old cert psa slabs from training. It can be installed via brew install tesseract on Mac.

### Card and corner crops

The last cells of `data/image_preprocessing.ipynb` go through `data/updated_cert_results.csv`, skip every row whose status isn't `keep`, and crop each card out of its slab using `src/card_crops.py`. The crops go to `data/images/processed/<listing folder>/`:

- `front_card.jpg`, `back_card.jpg`: the card, flattened to 630x880 (63:88)
- `{front,back}_{tl,tr,br,bl}.jpg`: the four corners, 224x224 (a square 15% of the card's width)

If a card can't be found, `<side>_debug.jpg` is written instead, showing where the card was expected. Per-listing results go to `data/crop_results.csv`. Rerunning the cells skips listings that are already done.

### Training the grade model

`src/train_grade.py` trains `GradeNet` (`src/grade_model.py`) to predict the PSA grade (1-10) from each listing's 8 corner crops and 2 flattened card images.

- **Model:** two ImageNet-pretrained ResNet-18s. One is shared by all 8 corners, with each corner mirrored to face the same way as a top-left corner, and pools them with mean and max. The other is shared by the front and back cards. A small MLP head on top outputs the grade.
- **Labels and splits:** labels come from the folder names. Qualified grades (e.g. `PSA_8_OC`) and half grades are dropped. `src/grade_data.py` builds a 70/15/15 train/val/test split, stratified by grade and keeping duplicate certs together, and saves it to `data/splits.csv`. The split is the same every time for a given seed.
- **Outputs:** each run writes `runs/<timestamp>/` containing `log.csv`, `best.pt` (best val accuracy), `metrics.json` (accuracy, within-1 accuracy, MAE, macro-F1 and confusion matrices) and `args.json`.

Run it locally from the repo root. It uses an NVIDIA GPU (CUDA) if there is one, then an Apple Silicon GPU (MPS), and otherwise the CPU, which is much slower:

```bash
python src/train_grade.py --limit 64 --epochs 1   # quick smoke test
python src/train_grade.py --eval-test             # full training + test-set score
```

To run on Google Colab:

1. Zip the crops with `cd data/images && zip -qr ../../processed.zip processed`.
2. Upload `processed.zip`, `data/crop_results.csv` and `data/updated_cert_results.csv` to `MyDrive/CardGraderCV/`.
3. Open `colab_train.ipynb` with a T4 GPU runtime and run all the cells.
