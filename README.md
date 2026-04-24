# CV + CNN + Transformer Number Plate Recognition (NPR) System

End-to-end FA project for Computer Vision: vehicle number plate localization, recognition, tracking, parking analytics, and cloud-ready deployment.

## What Makes This Project Strong

- Hybrid pipeline: classical CV localization + deep learning sequence recognition.
- CNN + Transformer architecture for robust character sequence decoding.
- Real-time REST inference service with FastAPI.
- Parking intelligence dashboard with Streamlit + Plotly.
- CI/CD-ready with GitHub Actions and containerized deployment.
- Monitoring hooks for latency, confidence drift proxy, and rolling accuracy.

## Repository Structure

- `src/preprocessing`: segmentation, region growing, edge contours, corner detection.
- `src/models`: CNN + Transformer model.
- `src/training`: losses, metrics, and training loop.
- `src/postprocessing`: duplicate suppression, analytics, monitoring.
- `src/tracking`: centroid-based vehicle tracking across frames.
- `src/api`: FastAPI service and inference pipeline.
- `dashboard`: Streamlit analytics UI.
- `scripts`: data split, train, evaluate entrypoints.
- `docker`: Dockerfile + compose for API/dashboard.
- `.github/workflows`: CI test workflow.
- `docs`: final report and presentation outlines.

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
```

## Data Preparation

Expected CSV format (`lpr.csv`):

- `images`: filename
- `labels`: plate text

Expected image folder:

- `cropped_lps/cropped_lps/*.jpg`

Generate train/val/test manifests (70/15/15):

```bash
python scripts/prepare_data.py
```

### Dataset 4 (Pascal VOC) Support

`datasets/dataset 4/indian license` is a Roboflow-exported Pascal VOC *detection* dataset (XML bounding boxes). It does **not** contain plate text labels, so it is used here to evaluate the *localization* (ROI extraction) stage.

Prepare manifests from the existing `train/valid/test` folders:

```bash
python scripts/prepare_dataset4_detection.py
```

This writes:

- `artifacts/manifests/dataset4_detection_train.csv`
- `artifacts/manifests/dataset4_detection_val.csv`
- `artifacts/manifests/dataset4_detection_test.csv`

Evaluate the classical localizer against ground-truth boxes (IoU):

```bash
python scripts/evaluate_localization.py --manifest artifacts/manifests/dataset4_detection_test.csv
```

Per-image results are saved to `artifacts/evals/localization_dataset4.csv`.

## Train

```bash
python scripts/train.py
```

Output:

- `artifacts/checkpoints/best_model.pt`
- `artifacts/checkpoints/history.json`

## Evaluate

```bash
python scripts/evaluate.py
```

Metrics:

- Character Accuracy
- Full Plate Accuracy

## Run API

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

Endpoints:

- `GET /health`
- `POST /predict` with multipart form-data:
	- `file`: image file (required)
	- `zone`: parking zone label like `A`, `B`, `C` (optional, default `A`)

Example using curl:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
	-F "file=@cropped_lps/cropped_lps/1.jpg" \
	-F "zone=A"
```

Each successful prediction is appended to `artifacts/analytics/events.csv`.

## Run Dashboard

```bash
streamlit run dashboard/app.py
```

## Docker

```bash
docker compose -f docker/docker-compose.yml up --build
```

## CI/CD

GitHub Actions workflow runs on `main` and `dev` branches:

- install dependencies
- run tests (`pytest`)

## Cloud Deployment Notes

Use this containerized API for AWS/GCP/Azure services such as:

- AWS ECS/EKS + ALB
- GCP Cloud Run/GKE
- Azure Container Apps/AKS

Optional next step: add model registry and scheduled retraining workflow.

## Suggested Branching Strategy

- `main`: stable releases
- `dev`: integration branch
- `feature/*`: scoped implementation work

## Final Submission Checklist

- trained checkpoint and metrics screenshot
- API demo recording with real image upload
- dashboard screenshots (zone occupancy, hourly traffic)
- CI pipeline success screenshot
- architecture and model explanation (see `docs/`)
