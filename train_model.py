"""ANA 680 Module 2 | Zachary LaLonde | Retrain and serialize XGBoost."""
import json
import pickle
import hashlib
import pandas as pd
import xgboost
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from model_utils import ROOT, FEATURES, MODEL_PATH, load_model, predict

def main():
    path = ROOT / 'data' / 'breast-cancer-wisconsin.data'
    raw = pd.read_csv(path, header=None, names=['SampleCodeNumber', *FEATURES, 'Class'], na_values='?')
    data = raw.dropna().copy()
    X = data[FEATURES].astype(float)
    y = data['Class'].astype(int)
    assert set(y.unique()) == {2, 4}
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    model = XGBClassifier(random_state=42, n_jobs=1, eval_metric='logloss')
    model.fit(X_train, (y_train == 4).astype(int))
    predictions = model.predict(X_test) * 2 + 2
    accuracy = float(accuracy_score(y_test, predictions))
    matrix = confusion_matrix(y_test, predictions, labels=[2, 4]).tolist()
    with MODEL_PATH.open('wb') as f:
        pickle.dump(model, f, protocol=4)
    reloaded = load_model()
    assert (reloaded.predict(X_test) * 2 + 2 == predictions).all()
    sample = {name: int(X_test.iloc[0][name]) for name in FEATURES}
    sample_pred = predict(reloaded, sample)
    assert sample_pred == int(predictions[0])
    report = dict(algorithm='XGBoost', xgboost_version=xgboost.__version__,
                  data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  original_records=len(raw), complete_records=len(data),
                  training_records=len(X_train), test_records=len(X_test),
                  random_state=42, test_size=0.25, accuracy=accuracy,
                  confusion_matrix=matrix, label_order=[2,4],
                  sample_features=sample, sample_actual=int(y_test.iloc[0]),
                  sample_prediction=sample_pred, pickle_reload_verified=True)
    (ROOT / 'model_results.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    print(f'Model saved: {MODEL_PATH.name}; reloaded predictions verified.')

if __name__ == '__main__':
    main()
