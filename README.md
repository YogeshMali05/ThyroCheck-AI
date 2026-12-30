# ThyroCheck AI

Explainable deep-learning tool that classifies thyroid nodules from ultrasound images, shows *why* with Grad-CAM heatmaps, and generates a clinician-ready PDF report.

> Research prototype. Not a medical device and not a diagnosis.

## Features
- **FibonacciNet** - residual CNN with Fibonacci-scaled stage widths (8-13-21-34-55), written from scratch in PyTorch (`src/thyrocheck/model.py`)
- **Explainable AI** - Grad-CAM heatmaps (`gradcam.py`)
- **Medical image pipeline** - augmentation (flip, rotation, brightness/contrast) with PyTorch/torchvision, OpenCV overlays
- **Automated PDF report** - ReportLab (`report.py`): prediction, probabilities, image + heatmap, disclaimer
- **Serving** - Streamlit app (`app_streamlit.py`) and FastAPI (`api.py`)

## Project structure
```
src/thyrocheck/  model, data, train, evaluate, gradcam, predict, report
tests/           smoke tests (model, Grad-CAM, PDF report)
app_streamlit.py api.py
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```

## Data
Download a thyroid ultrasound dataset (e.g. from Kaggle) and arrange it as one folder per class:
```
data/thyroid/benign/*.png
data/thyroid/malignant/*.png
```

## Train / evaluate
```bash
python -m src.thyrocheck.train --data data/thyroid --epochs 30
python -m src.thyrocheck.evaluate --data data/thyroid
```
Training is faster on a GPU (e.g. Google Colab).

## Run
```bash
streamlit run app_streamlit.py
uvicorn api:app --reload      # POST /predict, POST /report
```

## Results
_Add your own validation accuracy, recall and ROC-AUC here after training._

## Notes
Model layout follows the Fibonacci-width idea; compare with the source paper's exact specification before citing it as a reproduction.
