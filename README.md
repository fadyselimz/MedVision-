# MedVision-

## Run the image notebooks in Google Colab

1. In Colab, clone this repository into `/content/MedVision-`:
   ```python
   !git clone https://github.com/fadyselimz/MedVision-.git /content/MedVision-
   ```
2. Open and run all cells in `part_b_images/notebooks/01preprocessing_images.ipynb`. It installs KaggleHub if needed, downloads the source dataset, and creates the balanced images and train/validation/test split.
3. In the same Colab runtime, open and run all cells in `part_b_images/notebooks/02logistic_regression.ipynb`.

The generated dataset is stored in the Colab runtime under `part_b_images/data` and is lost when that runtime is deleted. Run preprocessing again after starting a fresh runtime.