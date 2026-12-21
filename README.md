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

### Grading your own card

Take a photo of the front and one of the back of a card, and get a predicted PSA grade. You don't need the dataset, the eBay keys or Tesseract for this, only a trained model.

**Setup** (once). You need Python 3.10 or newer; check with `python3 --version`. The one that comes with macOS is 3.9, so install a newer one (e.g. `brew install python@3.12`) and use `python3.12` in step 2.

1. Get the code. Until it's merged into `main`, it's on the `prediction-pipeline` branch:

   ```bash
   git fetch origin
   git switch prediction-pipeline
   ```

2. Create and activate a venv in the project root (skip creating it if you already have one), then install the dependencies:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Get a trained model. `runs/` isn't in git, so either train one (see above) or ask a teammate for their `best.pt` (about 90 MB) and put it in the project root. It must come from the same version of `src/grade_model.py`.

**Run it** from the project root, with the venv active:

```bash
python src/app.py --checkpoint best.pt                          # web page at http://127.0.0.1:7860
python src/app.py --checkpoint best.pt --lan                    # also opens on a phone on the same Wi-Fi
python src/predict.py front.jpg back.jpg --checkpoint best.pt   # command line; --save out/ keeps the crops
```

On the web page, add both photos and click *Grade this card*. Check that the green outlines follow the card's edges; if not, retake that photo. Press Ctrl+C in the terminal to stop the app.

If you trained a model yourself, leave out `--checkpoint`: the run in `runs/` with the lowest validation MAE is used (the same measure `train_grade.py` uses to pick its best epoch). Models trained before the switch to ordinal grading (December 2026) no longer load.

**How it works:**

1. **Crop** (`src/photo_crops.py`): finds the card's outline, flattens it to 630x880 and paints the area outside the rounded corners dark, as in the training crops. Loose cards, cards in PSA slabs and plain PSA scans all work.
2. **Predict** (`src/predict.py`): cuts the same corner crops as training and runs them through the same dataset code and `GradeNet`.
3. **Show** (`src/app.py`): the predicted grade, the most likely grades, the detected outline and any photo warnings.

For a good photo, lay the card on a plain surface that contrasts with its border, shoot from straight above, fill most of the frame, and keep it sharp. The model was trained only on slab scans and grades blurry cards too low, so blurry photos get a warning. It can't tell if the card is upside down or if the front and back are swapped.

On a phone, use the upload box and choose *Take Photo*. Browsers block the page's own camera button on `--lan` addresses because they aren't HTTPS. If the phone can't connect, allow incoming connections for Python when macOS asks (System Settings > Network > Firewall).
