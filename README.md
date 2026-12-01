### About

This repo contains the data collection and model development for a Pokemon card grade predictor using computer vision.

### Getting Started

- For data collection, generate the necessary APP, DEV, and CERT IDs from eBay developer program and place them in a .env file at the project root.
- For dependencies, create a venv file in the project root and install the required dependencies.
- Googles Tesseract OCR engine is used for cert # extraction and will need to be installed to filter out old cert psa slabs from training. It can be installed via brew install tesseract on Mac.
