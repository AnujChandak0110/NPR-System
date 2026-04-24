# Final Report Template (Computer Vision FA)

## 1. Abstract
Briefly describe the NPR system and key outcomes.

## 2. Problem Statement
Objective: build an end-to-end CNN + Transformer-based number plate recognition system with cloud-ready deployment and parking analytics.

## 3. Dataset and Data Handling
- Source dataset description
- Data schema (`images`, `labels`)
- Split strategy: 70% train, 15% val, 15% test
- Unseen parking-lot images for real-world evaluation

## 4. Preprocessing and CV Localization
- Image resize and normalization
- Augmentations: rotation, blur, brightness
- Annotation checks
- Segmentation:
  - Otsu thresholding
  - Region growing
  - Canny + contours
- Feature detection:
  - Harris corners for boundary/character junction support
- Combined localization strategy and benefits

## 5. Model Architecture
- CNN backbone: ResNet18 feature extractor
- Transformer encoder-decoder for sequence modeling
- Sequence output with CTC loss
- Architecture diagram and dimensions

## 6. Training Setup
- Hyperparameters (epochs, batch size, learning rate)
- Hardware and runtime
- Loss function and optimizer
- Validation protocol

## 7. Evaluation
- Character accuracy
- Full plate accuracy
- Confusion examples / qualitative predictions
- Unseen parking lot evaluation notes

## 8. Post-processing and Analytics
- Duplicate suppression using Levenshtein distance and time windows
- Zone mapping and occupancy estimation
- Timestamp-based traffic trend analysis

## 9. System Engineering
- FastAPI inference service
- Streamlit analytics dashboard
- Dockerized deployment
- CI/CD pipeline with GitHub Actions
- Monitoring metrics: latency, confidence drift proxy, rolling accuracy

## 10. Cloud Deployment Architecture
- Selected cloud platform
- Deployment topology (container + API + storage + monitoring)
- Scalability and operational notes

## 11. Challenges and Improvements
- OCR errors under blur/occlusion
- Domain shift under different camera setups
- Future enhancements: stronger detector, transformer pretraining, active learning

## 12. Conclusion
Summarize impact and readiness for real parking intelligence systems.
