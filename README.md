### About

This repo contains the data collection and model development for a Pokemon card grade predictor using computer vision.

### Getting Started

- For data collection, generate the necessary APP, DEV, and CERT IDs from eBay developer program and place them in a .env file at the project root.
- For dependencies, create a venv file in the project root and install the required dependencies.
- OpenCV is used to crop cards and corners out of the slab scans: `pip install opencv-python-headless`.
- Googles Tesseract OCR engine is used for cert # extraction and will need to be installed to filter out old cert psa slabs from training. It can be installed via brew install tesseract on Mac.

### Card and corner crops

The last cells of `data/image_preprocessing.ipynb` go through `data/updated_cert_results.csv`, skip every row whose status isn't `keep`, and crop each card out of its slab using `data/card_crops.py`. The crops go to `data/images/processed/<listing folder>/`:

- `front_card.jpg`, `back_card.jpg`: the card, flattened to 630x880 (63:88)
- `{front,back}_{tl,tr,br,bl}.jpg`: the four corners, 224x224 (a square 15% of the card's width)

If a card can't be found, `<side>_debug.jpg` is written instead, showing where the card was expected. Per-listing results go to `data/crop_results.csv`. Rerunning the cells skips listings that are already done.
