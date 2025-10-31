import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib


CSV_PATH = "attention_detection_dataset_v1.csv" 
MODEL_OUT = "focusbuddy_rf.pkl"
RANDOM_SEED = 42


def load_and_preprocess(path):
    df = pd.read_csv(path)
    df = df.fillna(0)
    if 'pose' in df.columns:
        df = pd.get_dummies(df, columns=['pose'], drop_first=True)
    X = df.drop(columns=['label'])
    y = df['label'].astype(int)
    return X, y

def main():
    X, y = load_and_preprocess(CSV_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))
    joblib.dump({'model': clf, 'feature_columns': X.columns.tolist()}, MODEL_OUT)
    print(f"Saved model -> {MODEL_OUT}")

if __name__ == "__main__":
    main()
