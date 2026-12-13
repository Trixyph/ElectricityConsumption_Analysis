
import pandas as pd
import numpy as np
import joblib
import json
import os
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_recall_curve, auc, confusion_matrix,
    recall_score, precision_score, f1_score
)
from features import clean, make_pipeline

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'initial_data.csv')
INCOMING_DIR = os.path.join(BASE_DIR, 'data', 'incoming')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
RANDOM_STATE = 29


def pr_auc_score(y_true, y_proba):
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    return auc(recall, precision)


def retrain():
    print("1. Загрузка накопленных данных.")
    df_old = pd.read_csv(DATA_PATH)
    batches = [
        pd.read_csv(os.path.join(INCOMING_DIR, f))
        for f in sorted(os.listdir(INCOMING_DIR))
        if f.endswith('.csv')
    ]
    df_all = pd.concat([df_old] + batches, ignore_index=True)
    df_all = clean(df_all)

    y = (df_all['Anomaly_Label'] == 'Abnormal').astype(int)
    X = df_all.drop(columns=['Anomaly_Label'])

    train_end = int(len(df_all) * 0.7)
    val_end = int(len(df_all) * 0.8)

    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
    X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]

    print(f"Train: {len(X_train)}")
    print(f"Validation: {len(X_val)}")
    print(f"Test: {len(X_test)}")

    print("\n2. Обучение претендента (v2).")
    model_v2 = make_pipeline(
        RandomForestClassifier(
            n_estimators=200,
            class_weight='balanced',
            random_state=RANDOM_STATE,
            n_jobs=1
        )
    )
    model_v2.fit(X_train, y_train)

    print("\n3. Подбор порога v2 на Validation.")
    y_proba_val = model_v2.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.01, 0.99, 100)
    costs = []

    for t in thresholds:
        y_pred = (y_proba_val >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_val, y_pred, labels=[0, 1]
        ).ravel()
        costs.append(fn * 10 + fp)

    best_t = float(thresholds[np.argmin(costs)])
    print(f"Порог v2: {best_t:.12f}")

    print("\n4. Сравнение моделей на общей тестовой выборке.")
    model_v1 = joblib.load(
        os.path.join(MODEL_DIR, 'model_v1.joblib')
    )

    proba_v1 = model_v1.predict_proba(X_test)[:, 1]
    proba_v2 = model_v2.predict_proba(X_test)[:, 1]

    pr_auc_v1 = pr_auc_score(y_test, proba_v1)
    pr_auc_v2 = pr_auc_score(y_test, proba_v2)
    improvement = pr_auc_v2 - pr_auc_v1

    print(f"PR-AUC v1: {pr_auc_v1:.3f}")
    print(f"PR-AUC v2: {pr_auc_v2:.3f}")
    print(f"Прирост PR-AUC: {improvement:.3f}")

    pred_v1 = (proba_v1 >= 0.198080808081).astype(int)
    pred_v2 = (proba_v2 >= best_t).astype(int)

    recall_v2 = recall_score(y_test, pred_v2)

    for version, pred in [('v1', pred_v1), ('v2', pred_v2)]:
        print(f"\nМетрики {version}:")
        print(f"Recall: {recall_score(y_test, pred):.3f}")
        print(f"Precision: {precision_score(y_test, pred, zero_division=0):.3f}")
        print(f"F1-score: {f1_score(y_test, pred):.3f}")

    print("\n5. Сохранение модели-претендента.")
    model_path = os.path.join(MODEL_DIR, 'model_v2.joblib')
    joblib.dump(model_v2, model_path)

    approved = bool(
        improvement > 0.01
        and pr_auc_v2 >= 0.65
        and recall_v2 >= 0.75
    )

    info = {
        "version": "v2",
        "trained": datetime.now().strftime("%Y-%m-%d"),
        "algorithm": "RandomForest (200 trees)",
        "threshold": best_t,
        "test_pr_auc": float(pr_auc_v2),
        "previous_test_pr_auc": float(pr_auc_v1),
        "test_recall": float(recall_v2),
        "improvement": float(improvement),
        "previous_version": "v1",
        "approved": approved
    }

    with open(os.path.join(MODEL_DIR, 'model_v2.json'),
              'w', encoding='utf-8') as f:
        json.dump(info, f, indent=4)

    if approved:
        print("Модель v2 удовлетворяет критериям замены.")
    else:
        print("Модель v2 не удовлетворяет критериям замены.")

    print("Модель v2 сохранена.")
    print("Активная версия пока не изменена.")


if __name__ == "__main__":
    retrain()
