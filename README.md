# 5-Class Animal Classification (CNN & Streamlit)

A deep learning image classification project using a Convolutional Neural Network (CNN) trained with TensorFlow/Keras to classify images into five animal categories: **cat**, **chicken**, **dog**, **horse**, and **sheep**, accompanied by an interactive **Streamlit** web application.

## Model & Evaluation
- **Model File:** `cnn_model-1.keras`
- **Validation Accuracy:** ~74.78%
- **Evaluation Artifacts:**
  - `training_curves.png`
  - `confusion_matrix.png`

## Repository Structure
- `shimo.py` — Training and evaluation script
- `streamlit.py` — Interactive Streamlit application for inference
- `cnn_model-1.keras` — Saved trained CNN model
- `test-image/` — Sample test images (`cat1.jpg`, `chicken1.jpg`, `dog1.jpg`, `horse1.jpg`, `sheep1.jpg`)
- `training_curves.png` — Accuracy and loss curves
- `confusion_matrix.png` — Confusion matrix visualization
- `.gitignore` — Excludes large datasets (`datasets/`), virtual environments (`tfenv/`), and cache files

> **Note:** The full dataset (~14,000 images, ~347 MB) and local virtual environment (`tfenv/`) are excluded from version control via `.gitignore`.

## How to Run Locally
1. Create and activate a virtual environment, then install the required packages (e.g., `tensorflow`, `streamlit`, `pillow`, `numpy`).
2. Run the Streamlit app from the project root directory:
   ```bash
   streamlit run streamlit.py
