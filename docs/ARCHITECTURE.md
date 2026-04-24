# System Architecture

## End-to-End Flow

1. Input vehicle image/frame
2. Classical CV localization:
   - threshold segmentation
   - region growing
   - edge + contour segmentation
   - Harris corner detection
3. ROI extraction and optional perspective handling
4. CNN backbone feature extraction
5. Transformer encoder-decoder sequence modeling
6. CTC-based decoding to plate text
7. Post-processing:
   - near-duplicate suppression (Levenshtein + time window)
   - parking zone mapping and occupancy analytics
8. Serving + monitoring:
   - FastAPI inference endpoint
   - latency and confidence drift proxy logging
   - Streamlit dashboard for operational insights

## Components

- `src/preprocessing/classical_localization.py`: CV localization stack.
- `src/models/cnn_transformer.py`: hybrid deep architecture.
- `src/training/*`: loss, metrics, and trainer.
- `src/postprocessing/*`: dedup, analytics, monitoring.
- `src/tracking/centroid_tracker.py`: vehicle IDs across frames.
- `src/api/main.py`: deployed REST layer.
- `dashboard/app.py`: analytics UI.

## Deployment Topology

- Container 1: FastAPI model service (`/predict`, `/health`)
- Container 2: Streamlit dashboard
- Shared volume: `artifacts/` for checkpoints and analytics outputs
- CI: GitHub Actions for test execution on each push/PR

## MLOps Hooks

- Drift proxy: confidence trend thresholding
- API latency: per-request capture
- Accuracy over time: rolling metric with optional delayed labels
