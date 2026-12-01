# Pneumonia Classification Using a Customized CNN (DL3 Lab 1)

Custom CNN trained from scratch (TensorFlow/Keras) on a limited, balanced chest X-ray subset (300 images, patient-level 70/15/15 split).

**Live demo:** https://huggingface.co/spaces/yaseminDL3/pneumonia-cnn-classifier

## Files
- `DL3_Lab1_Pneumonia_CNN.ipynb` - data preparation, preprocessing, CNN, training, evaluation
- `pneumonia_cnn.keras` - trained model
- `app.py` + `requirements.txt` - Gradio web app (image upload + prediction)
- `static_app/` - deployed version (same weights, TensorFlow.js), because Gradio Spaces now require a paid PRO plan on Hugging Face
- `training_curves.png`, `confusion_matrix.png`, `results.csv` - results

## Test-set results (positive class = Pneumonia)
| Metric | Value |
|---|---|
| Accuracy | 0.75 |
| Precision | 0.8235 |
| Recall / Sensitivity | 0.6364 |
| Specificity | 0.8636 |
| F1-score | 0.7179 |
| Final training loss | 0.4267 |
| Final validation loss | 0.2938 |
| Training time (s) | 79.5473 |
| Model size (MB) | 49.1109 |
| Inference time (ms / image) | 27.6056 |

> Academic use only. Not a medical diagnostic tool.
