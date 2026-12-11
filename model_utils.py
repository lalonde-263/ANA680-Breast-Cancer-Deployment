"""Shared training and prediction contract for the UCI Original dataset."""
from pathlib import Path
import pickle
import pandas as pd

ROOT = Path(__file__).resolve().parent
FEATURES = [
    'ClumpThickness', 'UniformityOfCellSize', 'UniformityOfCellShape',
    'MarginalAdhesion', 'SingleEpithelialCellSize', 'BareNuclei',
    'BlandChromatin', 'NormalNucleoli', 'Mitoses'
]
LABELS = ['Clump thickness', 'Uniformity of cell size', 'Uniformity of cell shape',
          'Marginal adhesion', 'Single epithelial cell size', 'Bare nuclei',
          'Bland chromatin', 'Normal nucleoli', 'Mitoses']
FIELDS = list(zip(FEATURES, LABELS))
MODEL_PATH = ROOT / 'breast_cancer_model.pkl'

def load_model():
    # Only deserialize the trusted, version-controlled artifact from this project.
    with MODEL_PATH.open('rb') as f:
        model = pickle.load(f)
    if list(model.feature_names_in_) != FEATURES:
        raise ValueError('Saved model feature order does not match the application.')
    return model

def predict(model, values):
    validated = []
    for name, label in FIELDS:
        try:
            value = int(values[name])
        except (KeyError, TypeError, ValueError, OverflowError):
            raise ValueError(f'{label} must be a whole number from 1 to 10.') from None
        # The application accepts integer strings, or actual integer values.
        if isinstance(values[name], bool) or (not isinstance(values[name], str) and values[name] != value) or not 1 <= value <= 10:
            raise ValueError(f'{label} must be a whole number from 1 to 10.')
        validated.append(value)
    frame = pd.DataFrame([validated], columns=FEATURES, dtype=float)
    encoded = int(model.predict(frame)[0])
    return 4 if encoded == 1 else 2
