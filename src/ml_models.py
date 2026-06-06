# ml_models.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report)
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess(data_path, sample_frac=1.0):
    """Load enriched dataset, select features, split train/test."""
    df = pd.read_csv(data_path)
    if sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=42)
    
    # Features: V1-V28, Amount, and optionally category encoded
    # For simplicity, use only V1-V28 + Amount (proven effective)
    feature_cols = [f'V{i}' for i in range(1,29)] + ['Amount']
    X = df[feature_cols]
    y = df['Class']
    
    # Time-based split (last 20% as test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test

def train_random_forest(X_train, y_train):
    pipeline = ImbPipeline([
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=42)),
        ('classifier', RandomForestClassifier(random_state=42, n_jobs=-1))
    ])
    param_dist = {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [10, 20, None],
        'classifier__min_samples_split': [2, 5],
        'classifier__class_weight': ['balanced', 'balanced_subsample', None]
    }
    search = RandomizedSearchCV(pipeline, param_dist, n_iter=10, cv=3, 
                                scoring='f1', n_jobs=-1, random_state=42)
    search.fit(X_train, y_train)
    print("Best RF params:", search.best_params_)
    return search.best_estimator_

def train_xgboost(X_train, y_train):
    pipeline = ImbPipeline([
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=42)),
        ('classifier', XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss'))
    ])
    param_dist = {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [3, 6, 10],
        'classifier__learning_rate': [0.01, 0.1],
        'classifier__scale_pos_weight': [1, (len(y_train)-sum(y_train))/sum(y_train)]  # imbalance
    }
    search = RandomizedSearchCV(pipeline, param_dist, n_iter=10, cv=3,
                                scoring='f1', n_jobs=-1, random_state=42)
    search.fit(X_train, y_train)
    print("Best XGBoost params:", search.best_params_)
    return search.best_estimator_

def train_knn_outlier(X_train, y_train):
    # KNN as distance-based anomaly; we'll use a simple approach: train on normal only.
    normal = X_train[y_train==0]
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsClassifier(n_neighbors=5))
    ])
    pipeline.fit(X_train, y_train)  # supervised training for consistency, but it's a classifier
    return pipeline

def train_svm(X_train, y_train):
    pipeline = ImbPipeline([
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=42)),
        ('classifier', SGDClassifier(loss='hinge', random_state=42, class_weight='balanced'))
    ])
    param_dist = {
        'classifier__alpha': [0.0001, 0.001, 0.01],
        'classifier__penalty': ['l2', 'l1', 'elasticnet']
    }
    search = RandomizedSearchCV(pipeline, param_dist, n_iter=5, cv=3,
                                scoring='f1', n_jobs=-1, random_state=42)
    search.fit(X_train, y_train)
    print("Best SVM params:", search.best_params_)
    return search.best_estimator_

def evaluate_model(model, X_test, y_test, model_name=""):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1] if hasattr(model, 'predict_proba') else None
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    if y_proba is not None:
        auc = roc_auc_score(y_test, y_proba)
    else:
        auc = None
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n--- {model_name} ---")
    print(classification_report(y_test, y_pred))
    print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, AUC: {auc}")
    print("Confusion Matrix:\n", cm)
    return f1, auc

def train_all_models(data_path='data/processed/creditcard_enriched.csv'):
    X_train, X_test, y_train, y_test = load_and_preprocess(data_path)
    
    print("Training Random Forest...")
    rf = train_random_forest(X_train, y_train)
    joblib.dump(rf, 'models/rf_model.pkl')
    evaluate_model(rf, X_test, y_test, "Random Forest")
    
    print("\nTraining XGBoost...")
    xgb = train_xgboost(X_train, y_train)
    joblib.dump(xgb, 'models/xgb_model.pkl')
    evaluate_model(xgb, X_test, y_test, "XGBoost")
    
    print("\nTraining KNN...")
    knn = train_knn_outlier(X_train, y_train)
    joblib.dump(knn, 'models/knn_model.pkl')
    evaluate_model(knn, X_test, y_test, "KNN")
    
    print("\nTraining SVM...")
    svm = train_svm(X_train, y_train)
    joblib.dump(svm, 'models/svm_model.pkl')
    evaluate_model(svm, X_test, y_test, "SVM")
    
    return rf, xgb, knn, svm

if __name__ == '__main__':
    train_all_models()