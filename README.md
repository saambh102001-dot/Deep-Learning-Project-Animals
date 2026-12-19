# 5-Class Animal Classification (CNN & Streamlit)

A deep learning image classification project using a Convolutional Neural Network (CNN), trained with TensorFlow/Keras, to recognize five animal categories: **cat, chicken, dog, horse, and sheep**. A Streamlit application allows users to upload an image and view its predicted animal category and confidence score.

## Dataset

The project uses five categories from the [Animals-10 dataset on Kaggle](https://www.kaggle.com/datasets/alessiocorrado99/animals10).

- Total images: 14,072
- Training images: 11,257 (80%)
- Validation images: 2,815 (20%)
- Input size: 128 × 128 RGB pixels
- Preprocessing: image resizing and normalization to the range [0, 1]

## Model Architecture

The CNN uses three convolutional layers (32, 64, and 128 filters) with ReLU activation and max pooling, followed by a 128-unit dense layer and a five-class softmax output. Dropout (0.5), L2 regularization, and balanced class weights help address overfitting and class imbalance.

The model was trained for 12 epochs using the Adam optimizer with a batch size of 32 and sparse categorical cross-entropy loss.

## Model Evaluation

Saved model: `cnn_model-1.keras`

The following results are from the latest documented training run:

| Metric | Result |
| --- | ---: |
| Training accuracy | 84.54% |
| Validation accuracy | 75.24% |
| Training loss | 0.4601 |
| Validation loss | 0.9520 |
| Correct validation predictions | 2,118 / 2,815 |
| Incorrect validation predictions | 697 / 2,815 |

The validation accuracy improved from 68.56% in the earlier model to 75.24% (6.68 percentage points). No separate independent test-set accuracy was established.

The local Streamlit demonstration successfully classified a cat image with **98.91% confidence**. This is the confidence score for that individual prediction, not overall model accuracy.

Evaluation figures:

- `training_curves.png` — Training and validation accuracy and loss
- `confusion_matrix.png` — Validation confusion matrix

## Repository Structure

- `shimo.py` — Model training and evaluation script
- `streamlit.py` — Streamlit application for image classification
- `cnn_model-1.keras` — Saved trained CNN model
- `test-image/` — Sample animal images for demonstration
- `training_curves.png` — Accuracy and loss curves
- `confusion_matrix.png` — Confusion matrix visualization
- `.gitignore` — Excludes datasets, virtual environments, and cache files

The full dataset and local virtual environment (`tfenv/`) are excluded from version control.

## How to Run Locally

1. Download or clone this repository and open its root directory.
2. Create and activate a Python virtual environment if needed.
3. Install the application and training dependencies:

   ```bash
   pip install tensorflow streamlit pillow numpy matplotlib scikit-learn
   ```

4. Make sure the saved model file (`cnn_model-1.keras`) is in the project directory.
5. Start the Streamlit application:

   ```bash
   streamlit run streamlit.py
   ```

6. Open [http://localhost:8501/](http://localhost:8501/) in your browser.
7. Upload an image of one of the five supported animals and select **Classify Animal** to view the prediction and confidence score.

To retrain the model, download the dataset, place it in the dataset location expected by `shimo.py`, and run:

```bash
python shimo.py
```

Retraining is not required to use the application if the saved model is available.

## Deployment

The application has been demonstrated locally using Streamlit at http://localhost:8501/. The address is accessible on the host computer while Streamlit is running; it is not a public online deployment URL.

## Limitations and Future Improvements

The model supports only the five selected animal classes. Visual similarities between animals and class imbalance can affect prediction performance. Future improvements include data augmentation, transfer learning, and evaluation using an independent test set.

## Course

CSDS4208 — Deep Learning, Semester 1 (2026–2027).
