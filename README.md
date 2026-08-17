# Barbados OCR — Zindi Competition

Optical Character Recognition (OCR) project for the Zindi machine learning competition focused on Barbados-related documents.

## Overview

This repository contains code and notebooks for solving the Zindi OCR challenge. The goal is to build a model that accurately extracts text from scanned Barbadian documents.

## Project Structure

```
Barbedos_OCR/
├── data/               # Raw and processed data (not committed)
├── notebooks/          # Jupyter notebooks for exploration and training
├── src/                # Source code for data processing and modelling
└── README.md
```

## Getting Started

1. Download the competition data from [Zindi](https://zindi.africa/) and place it in the `data/` directory.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the notebooks in the `notebooks/` directory.

## Approach

- Pre-process scanned document images (deskewing, noise removal, binarisation).
- Apply an OCR engine (e.g., Tesseract or a deep-learning model).
- Post-process extracted text to improve accuracy.
