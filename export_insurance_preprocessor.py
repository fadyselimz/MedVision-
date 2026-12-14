"""One-time offline repair for the latest numerical notebook's missing preprocessor.
Prefer exporting the original fitted `preprocessor` from that notebook if available.
This script reconstructs it using the same CSV, split and feature engineering and
verifies the transformed train rows against the saved KNN before writing anything.
Run from the project root: python export_insurance_preprocessor.py
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted
from sklearn.neighbors import KNeighborsRegressor


def main():
    root = Path(__file__).resolve().parent / 'part_a_numerical'
    models = root / 'models'
    output = models / 'insurance_preprocessor.joblib'
    if output.exists():
        print(f'Already exists; not overwriting: {output}')
        return
    df = pd.read_csv(root / 'insurance.csv').drop_duplicates().reset_index(drop=True)
    if len(df) != 1337:
        raise ValueError('Expected 1337 deduplicated rows, as recorded in the latest notebook. Use the exact training CSV.')
    X_train, _, _, _ = train_test_split(df.drop(columns=['charges']), df['charges'], test_size=0.30, random_state=42)
    X_train = X_train.copy()
    smoker = (X_train['smoker'] == 'yes').astype(int)
    X_train['obese_smoker'] = ((smoker == 1) & (X_train['bmi'] >= 30)).astype(int)
    X_train['smoker_age'] = smoker * X_train['age']
    X_train['bmi_smoker'] = smoker * X_train['bmi']
    prep = ColumnTransformer([
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]),
         ['age', 'bmi', 'children', 'smoker_age', 'bmi_smoker']),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(
            categories=[['male', 'female'], ['no', 'yes'], ['northeast', 'northwest', 'southeast', 'southwest']],
            drop='first', handle_unknown='ignore'))]), ['sex', 'smoker', 'region']),
        ('fe', 'passthrough', ['obese_smoker'])
    ])
    transformed = prep.fit_transform(X_train)
    ensemble = joblib.load(models / 'insurance_model.joblib')
    check_is_fitted(ensemble)
    knn = getattr(ensemble, 'named_estimators_', {}).get('knn')
    if not isinstance(knn, KNeighborsRegressor):
        raise ValueError('insurance_model.joblib must be the latest fitted VotingRegressor containing KNN.')
    check_is_fitted(knn)
    def dense(x):
        return x.toarray() if hasattr(x, 'toarray') else np.asarray(x)
    a, b = dense(transformed), dense(knn._fit_X)
    if a.shape != (935, 11) or a.shape != b.shape or not np.allclose(a, b, rtol=1e-7, atol=1e-8):
        raise ValueError('Training features do not match the saved KNN. No file written. Export the original preprocessor from the training notebook instead.')
    joblib.dump(prep, output)
    print(f'Verified against saved ensemble KNN and exported: {output}')


if __name__ == '__main__':
    main()
