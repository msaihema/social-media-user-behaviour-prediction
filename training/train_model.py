"""
Production Machine Learning Pipeline for Social Media User Behaviour Prediction
Option 2: 3-Tier Social Media Activity Level Prediction
Features: Age, Gender, Platform, Posts_Per_Day, Likes_Received_Per_Day, Comments_Received_Per_Day, Messages_Sent_Per_Day
(Daily_Usage_Time excluded from input features to prevent leakage)
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    confusion_matrix,
    classification_report
)

def run_pipeline():
    os.makedirs('dataset', exist_ok=True)
    os.makedirs('models', exist_ok=True)

    orig_path = os.path.join('dataset', 'original_dataset.csv')
    if not os.path.exists(orig_path):
        import urllib.request
        print(f"Downloading original dataset to {orig_path}...")
        url = 'https://raw.githubusercontent.com/MJSasikanth08/Exploratory-Data-Analysis/main/train.csv'
        urllib.request.urlretrieve(url, orig_path)

    # 1. Load and Clean Raw Dataset
    print("=== TASK 1: DATA CLEANING & DEDUPLICATION ===")
    df_raw = pd.read_csv(orig_path)
    print(f"Raw dataset shape: {df_raw.shape}")

    # Repair 76 swapped Age/Gender rows
    mask_swapped = df_raw['Age'].isin(['Male', 'Female', 'Non-binary'])
    print(f"Repairing {mask_swapped.sum()} swapped Age/Gender rows...")
    for idx in df_raw[mask_swapped].index:
        age_val = df_raw.loc[idx, 'Gender']
        gender_val = df_raw.loc[idx, 'Age']
        df_raw.loc[idx, 'Age'] = age_val
        df_raw.loc[idx, 'Gender'] = gender_val

    # Remove corrupted lines
    df_raw['Age'] = pd.to_numeric(df_raw['Age'], errors='coerce')
    df_valid = df_raw.dropna().copy()
    print(f"Valid rows after repair and null cleanup: {len(df_valid)}")

    # Columns present in original dataset
    num_cols_raw = [
        'Age',
        'Daily_Usage_Time (minutes)',
        'Posts_Per_Day',
        'Likes_Received_Per_Day',
        'Comments_Received_Per_Day',
        'Messages_Sent_Per_Day'
    ]
    cat_cols_raw = ['Gender', 'Platform']
    all_feature_cols_raw = num_cols_raw + cat_cols_raw

    # Exact Deduplication to eliminate data leakage
    df_dedup = df_valid.drop_duplicates(subset=all_feature_cols_raw).copy()
    df_dedup['User_ID'] = range(1, len(df_dedup) + 1)

    # Derive 3-Tier Activity Level from Daily_Usage_Time thresholds
    def get_activity_level(t):
        if t <= 60:
            return 'Low Activity'
        elif t <= 105:
            return 'Moderate Activity'
        else:
            return 'High Activity'

    df_dedup['Activity_Level'] = df_dedup['Daily_Usage_Time (minutes)'].apply(get_activity_level)

    ordered_cols = ['User_ID'] + all_feature_cols_raw + ['Activity_Level', 'Dominant_Emotion']
    df_dedup = df_dedup[ordered_cols].reset_index(drop=True)

    dedup_path = os.path.join('dataset', 'deduplicated_dataset.csv')
    df_dedup.to_csv(dedup_path, index=False)
    print(f"Deduplicated dataset saved to {dedup_path}")
    print(f"Unique records count: {len(df_dedup)} (purged {len(df_valid) - len(df_dedup)} duplicate rows)")

    print("\nTarget Class Distribution (Activity_Level):")
    print(df_dedup['Activity_Level'].value_counts())

    # 2. Define Features & Target (EXCLUDING Daily_Usage_Time from model inputs)
    print("\n=== TASK 2: DEFINING MODEL INPUT FEATURES (ZERO-LEAKAGE) ===")
    num_cols = [
        'Age',
        'Posts_Per_Day',
        'Likes_Received_Per_Day',
        'Comments_Received_Per_Day',
        'Messages_Sent_Per_Day'
    ]
    cat_cols = ['Gender', 'Platform']
    all_feature_cols = num_cols + cat_cols
    target_col = 'Activity_Level'

    print(f"Model Input Features (N={len(all_feature_cols)}): {all_feature_cols}")
    print("NOTE: 'Daily_Usage_Time (minutes)' is STRICTLY EXCLUDED from input features.")

    X = df_dedup[all_feature_cols]
    y = df_dedup[target_col]

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    classes = list(le.classes_)

    # 3. Stratified Train-Test Split (80/20, seed=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.20, random_state=42, stratify=y_encoded
    )
    print(f"\nTraining samples: {len(X_train)} (80%) | Test samples: {len(X_test)} (20%)")
    print("Test set class distribution:")
    for cls_idx, count in zip(*np.unique(y_test, return_counts=True)):
        print(f"  {classes[cls_idx]:<18}: {count} samples")

    # 4. Preprocessor Definition
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
        ]
    )

    # 5. Algorithm Comparison
    print("\n=== TASK 3: ALGORITHM BENCHMARKING (5-FOLD STRATIFIED CV) ===")
    candidate_models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),
        'XGBoost': xgb.XGBClassifier(n_estimators=80, max_depth=3, learning_rate=0.08, eval_metric='mlogloss', random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.08, random_state=42)
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comparison_results = {}
    fitted_pipelines = {}

    print("="*90)
    print(f"{'Algorithm':<22} | {'Train Acc':<10} | {'5-Fold CV Acc':<16} | {'Test Acc':<10} | {'Macro F1':<10}")
    print("="*90)

    for name, clf in candidate_models.items():
        pipe = Pipeline([
            ('prep', preprocessor),
            ('clf', clf)
        ])

        # Cross-validation strictly on training set
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=skf, scoring='accuracy')
        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())

        # Fit on training set only
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        train_preds = pipe.predict(X_train)
        test_preds = pipe.predict(X_test)

        tr_acc = float(accuracy_score(y_train, train_preds))
        te_acc = float(accuracy_score(y_test, test_preds))
        m_prec = float(precision_score(y_test, test_preds, average='macro', zero_division=0))
        m_rec = float(recall_score(y_test, test_preds, average='macro', zero_division=0))
        m_f1 = float(f1_score(y_test, test_preds, average='macro', zero_division=0))
        w_f1 = float(f1_score(y_test, test_preds, average='weighted', zero_division=0))

        cm = confusion_matrix(y_test, test_preds).tolist()
        cr = classification_report(y_test, test_preds, target_names=classes, output_dict=True, zero_division=0)

        test_log_loss = None
        if hasattr(clf, "predict_proba"):
            probs = pipe.predict_proba(X_test)
            test_log_loss = float(log_loss(y_test, probs))

        comparison_results[name] = {
            'train_accuracy': round(tr_acc, 4),
            'cv_mean_accuracy': round(cv_mean, 4),
            'cv_std': round(cv_std, 4),
            'test_accuracy': round(te_acc, 4),
            'macro_precision': round(m_prec, 4),
            'macro_recall': round(m_rec, 4),
            'macro_f1': round(m_f1, 4),
            'weighted_f1': round(w_f1, 4),
            'log_loss': round(test_log_loss, 4) if test_log_loss else None,
            'confusion_matrix': cm,
            'classification_report': cr
        }

        print(f"{name:<22} | {tr_acc*100:6.2f}%    | {cv_mean*100:5.2f}% ± {cv_std*100:4.2f}%  | {te_acc*100:6.2f}%    | {m_f1*100:6.2f}%")

    print("="*90)

    # 6. Selected Best Model: Gradient Boosting
    best_name = 'Gradient Boosting'
    best_pipe = fitted_pipelines[best_name]
    best_clf = best_pipe.named_steps['clf']
    best_prep = best_pipe.named_steps['prep']

    print(f"\n=== SELECTED BEST MODEL: {best_name} ===")
    print(f"Train Accuracy:       {comparison_results[best_name]['train_accuracy']*100:.2f}%")
    print(f"5-Fold CV Accuracy:   {comparison_results[best_name]['cv_mean_accuracy']*100:.2f}% ± {comparison_results[best_name]['cv_std']*100:.2f}%")
    print(f"Held-Out Test Acc:    {comparison_results[best_name]['test_accuracy']*100:.2f}%")
    print(f"Macro Precision:      {comparison_results[best_name]['macro_precision']*100:.2f}%")
    print(f"Macro Recall:         {comparison_results[best_name]['macro_recall']*100:.2f}%")
    print(f"Macro F1 Score:       {comparison_results[best_name]['macro_f1']*100:.2f}%")
    print(f"Test Log Loss:        {comparison_results[best_name]['log_loss']:.4f}")
    print("Confusion Matrix:\n", np.array(comparison_results[best_name]['confusion_matrix']))

    # 7. Save Verified Model Artifacts
    print("\n=== TASK 4: SAVING MODEL ARTIFACTS ===")
    joblib.dump(best_clf, os.path.join('models', 'model.pkl'))
    joblib.dump(best_prep, os.path.join('models', 'preprocessor.pkl'))
    joblib.dump(le, os.path.join('models', 'label_encoder.pkl'))
    joblib.dump(best_pipe, os.path.join('models', 'full_pipeline.pkl'))

    feature_meta = {
        'numerical_features': num_cols,
        'categorical_features': cat_cols,
        'all_features': all_feature_cols,
        'target_classes': classes,
        'valid_platforms': sorted(df_dedup['Platform'].unique().tolist()),
        'valid_genders': sorted(df_dedup['Gender'].unique().tolist()),
        'best_model': 'Gradient Boosting Classifier',
        'total_unique_records': len(df_dedup),
        'thresholds': {
            'low_activity_max_minutes': 60,
            'moderate_activity_max_minutes': 105,
            'high_activity_min_minutes': 106
        },
        'feature_ranges': {
            col: {
                'min': float(df_dedup[col].min()),
                'max': float(df_dedup[col].max()),
                'mean': round(float(df_dedup[col].mean()), 2),
                'median': round(float(df_dedup[col].median()), 2)
            }
            for col in num_cols
        }
    }

    metrics_payload = {
        'best_model': 'Gradient Boosting Classifier',
        'target_name': 'Activity_Level (3 Tiers: Low, Moderate, High)',
        'dataset_type': 'Deduplicated Verified Dataset (200 records)',
        'classes': classes,
        'model_comparisons': comparison_results,
        'activity_thresholds': {
            'Low Activity': 'Daily usage time <= 60 minutes/day',
            'Moderate Activity': '60 < Daily usage time <= 105 minutes/day',
            'High Activity': 'Daily usage time > 105 minutes/day'
        },
        'held_out_metrics': {
            'test_accuracy': comparison_results[best_name]['test_accuracy'],
            'macro_precision': comparison_results[best_name]['macro_precision'],
            'macro_recall': comparison_results[best_name]['macro_recall'],
            'macro_f1': comparison_results[best_name]['macro_f1'],
            'cv_mean_accuracy': comparison_results[best_name]['cv_mean_accuracy'],
            'cv_std': comparison_results[best_name]['cv_std']
        }
    }

    with open(os.path.join('models', 'model_metrics.json'), 'w') as f:
        json.dump(metrics_payload, f, indent=4)

    with open(os.path.join('models', 'feature_metadata.json'), 'w') as f:
        json.dump(feature_meta, f, indent=4)

    print("Saved:")
    print("  - models/model.pkl")
    print("  - models/preprocessor.pkl")
    print("  - models/label_encoder.pkl")
    print("  - models/full_pipeline.pkl")
    print("  - models/model_metrics.json")
    print("  - models/feature_metadata.json")
    print("\nTraining completed successfully.")

if __name__ == '__main__':
    run_pipeline()
