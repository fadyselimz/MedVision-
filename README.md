# MedVision — Medical Machine Learning Platform

MedVision is an academic machine learning project that explores three types of medical data: numerical patient records, chest X-ray images, and clinical text. It combines regression, classification, and clustering in a single interactive Streamlit application called **Clinical Insight**.

The project demonstrates the complete ML workflow, from data exploration and preprocessing to model training, evaluation, and deployment of saved models.

## Project Overview

| Section | Task | Input | Output |
| --- | --- | --- | --- |
| Part A — Numerical | Regression | Patient and insurance information | Estimated medical insurance charges |
| Part B — Images | Classification and clustering | Chest X-ray image | Predicted image class |
| Part C — Text | Multiclass classification | English clinical transcription | Predicted medical specialty |

## Part A — Medical Insurance Cost Prediction

Uses the Medical Insurance dataset (`insurance.csv`), containing 1,338 records before duplicate removal, to estimate insurance charges based on age, sex, BMI, number of children, smoking status, and region.

- **Preprocessing:** duplicate removal, feature engineering, scaling, and one-hot encoding. The fitted preprocessing pipeline produces 11 features.
- **Models:** Linear Regression, K-Nearest Neighbors (KNN) Regression, and a weighted ensemble (70% Linear Regression + 30% KNN).
- **From scratch:** Linear Regression, KNN, and their weighted ensemble are also implemented and evaluated in the notebook.
- **Evaluation:** MAE, RMSE, and R².

## Part B — Chest X-ray Classification

Uses the [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database). The balanced dataset contains 4,792 images across four classes: COVID, Lung Opacity, Normal, and Viral Pneumonia.

- **Preprocessing:** grayscale conversion, resizing to 128 × 128 pixels, scaling pixel values to [0, 1], and flattening. Additional normalization and dimensionality reduction are applied according to the selected model.
- **Models:** Logistic Regression, KNN, K-Means, Random Forest, Extra Trees, Histogram Gradient Boosting, Soft Voting, and Stacking. The ensemble experiments also include Logistic Regression with RBF kernel features.
- **Clustering:** K-Means uses PCA and a cluster-to-class mapping learned from training labels; it does not produce class probabilities.
- **Evaluation:** accuracy, classification reports, confusion matrices, and clustering metrics.
- **Final ensemble:** Stacking with five base estimators and a Logistic Regression meta-model, using PCA with 100 components.

## Part C — Medical Text Classification

Uses the Medical Transcriptions dataset (`mtsamples.csv`) to classify English clinical notes into 17 medical specialties. After cleaning and filtering, the training notebook uses 2,173 records.

- **Preprocessing:** text cleaning, lowercasing, stop-word removal while preserving negation words, and duplicate removal.
- **Feature extraction:** TF-IDF with unigrams and bigrams and a maximum vocabulary size of 20,000 features.
- **Models:** Logistic Regression, Linear SVM, Soft Voting Ensemble with probability calibration, and multiclass Logistic Regression implemented from scratch using NumPy.
- **Evaluation:** accuracy, precision, recall, Macro F1-score, and confusion matrices. Macro F1 is especially important because the dataset is imbalanced.

## Training and Evaluation

The three sections use approximately 70% training, 15% validation, and 15% testing splits. The image and text datasets use stratified splitting to preserve class proportions. Preprocessing is fitted on training data, and hyperparameters are selected using validation results or cross-validation within the training set. The selected image ensemble is refitted on training and validation data before final testing.

### Selected Test Results

| Section | Model | Reported test performance |
| --- | --- | --- |
| Numerical | Weighted Linear Regression + KNN | R²: 0.8744 · MAE: 2,399.08 · RMSE: 4,629.07 |
| Images | Stacking Ensemble | Accuracy: 82.48% |
| Text | Linear SVM | Accuracy: 87.12% · Macro F1: 76.34% |

These are results recorded in the repository notebooks, not clinical validation results. Retraining with different datasets, splits, or software versions may produce different results.

## Clinical Insight — Streamlit GUI

The GUI brings all three tasks together and allows users to select a saved model in each section.

| Page | Available models |
| --- | --- |
| Insurance | Linear Regression, KNN Regression, weighted ensemble |
| Medical File | Logistic Regression, KNN Classification, K-Means Clustering, Stacking Ensemble |
| Medical AI | Linear SVM, Logistic Regression, Soft Voting Ensemble, Logistic Regression from Scratch |

The text interface includes synthetic example notes, top-three predictions, all-class scores, and model comparison. Probabilities are shown only for models that produce them; Linear SVM displays decision scores instead. The application loads trained artifacts and performs inference without retraining models.

## Project Structure

```text
MedVision-/
├── app.py
├── export_insurance_preprocessor.py
├── requirments.txt
├── README.md
├── part_a_numerical/
│   ├── Medical_Insurance_Cost_Prediction.ipynb
│   ├── insurance.csv
│   └── models/
├── part_b_images/
│   ├── data/
│   ├── notebooks/
│   │   ├── 01preprocessing_images.ipynb
│   │   ├── 02logistic_regression.ipynb
│   │   ├── 03KNN.ipynb
│   │   ├── 04Kmeans.ipynb
│   │   └── 05Ensemble.ipynb
│   └── models/
└── part_c_text/
    ├── data/
    ├── 01_data_understanding.ipynb
    ├── 02_text_classification.ipynb
    ├── 03_evaluation_and_bonus.ipynb
    └── models/
```

## Getting Started

Clone the repository and open its root directory:

```bash
git clone https://github.com/fadyselimz/MedVision-.git
cd MedVision-
```

Create and activate a virtual environment (Windows PowerShell; use a Python installation compatible with the saved artifacts):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirments.txt
```

The requirements filename above matches the current repository. Use Streamlit 1.39 or newer.

**Model compatibility:** the saved image ensemble was trained with scikit-learn 1.6.1. Match the training environment when loading saved `joblib` artifacts; the unpinned requirements alone do not guarantee compatibility. Python 3.12 is a suitable interpreter for scikit-learn 1.6.1, but other models must also be exported using a compatible environment.

### Prepare the saved models

Trained `.joblib` files and large image datasets are excluded from Git. Obtain the trusted artifacts from the project team, or regenerate them using the corresponding notebooks:

- **Numerical:** run the numerical notebook and export its fitted preprocessor if it is not already saved. The root-level helper `python export_insurance_preprocessor.py` can reconstruct and validate the preprocessor against the saved KNN model.
- **Images:** run notebooks 01–05 in order, adapting their Google Colab/Drive paths if necessary, and place the saved models under `part_b_images/models/`.
- **Text:** run notebooks 01–03 in order and retain the saved TF-IDF vectorizer and classifiers under `part_c_text/models/`.

With the required artifacts in place, start the application from the project root:

```bash
python -m streamlit run app.py
```

## Technology Stack

**Python · NumPy · pandas · scikit-learn · SciPy · Pillow · Matplotlib · Seaborn · Joblib · Jupyter Notebook · Streamlit**

## Limitations

The models are limited by the size, coverage, and quality of their training datasets. In particular, the text dataset has class imbalance and overlapping specialty/report categories, which can lead to misclassification of underrepresented specialties. Model probabilities do not represent clinical certainty, and the image models have not been clinically validated.

**MedVision is an academic demonstration, not a medical diagnostic system or a substitute for professional medical advice.**
