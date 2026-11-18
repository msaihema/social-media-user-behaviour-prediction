"""
Training Pipeline for Social Media User Behaviour & Well-Being Prediction
Project: Social Media User Behaviour Prediction
Dataset: Social Media Usage and Emotional Well-Being (Emirhan Bulut, Kaggle / MIT License)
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
    confusion_matrix,
    classification_report
)

def run_pipeline():
    os.makedirs('dataset', exist_ok=True)
    os.makedirs('models', exist_ok=True)

    dataset_path = os.path.join('dataset', 'original_dataset.csv')
    if not os.path.exists(dataset_path):
        import urllib.request
        print(f"Dataset not found at {dataset_path}. Downloading...")
        url = 'https://raw.githubusercontent.com/MJSasikanth08/Exploratory-Data-Analysis/main/train.csv'
        urllib.request.urlretrieve(url, dataset_path)
        print("Download complete.")

    print("Loading original dataset...")
    df = pd.read_csv(dataset_path)
    print(f"Raw shape: {df.shape}")

    # 1. Clean and align data
    # Some rows have swapped Age and Gender values
    mask_swapped = df['Age'].isin(['Male', 'Female', 'Non-binary'])
    print(f"Detected {mask_swapped.sum()} rows with swapped Age/Gender. Repairing...")
    for idx in df[mask_swapped].index:
        age_val = df.loc[idx, 'Gender']
        gender_val = df.loc[idx, 'Age']
        df.loc[idx, 'Age'] = age_val
        df.loc[idx, 'Gender'] = gender_val

    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    df = df.dropna().copy()
    
    # Save clean dataset
    cleaned_path = os.path.join('dataset', 'cleaned_dataset.csv')
    df.to_csv(cleaned_path, index=False)
    print(f"Cleaned dataset saved to {cleaned_path}. Shape: {df.shape}")

    # 2. Feature definition
    num_cols = [
        'Age',
        'Daily_Usage_Time (minutes)',
        'Posts_Per_Day',
        'Likes_Received_Per_Day',
        'Comments_Received_Per_Day',
        'Messages_Sent_Per_Day'
    ]
    cat_cols = ['Gender', 'Platform']
    target_col = 'Dominant_Emotion'

    X = df[num_cols + cat_cols]
    y = df[target_col]

    print("\nTarget Class Distribution:")
    print(y.value_counts())

    # Encode target labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    classes = list(le.classes_)
    print(f"\nClasses ({len(classes)}): {classes}")

    # Train / Test split (Stratified 80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.20, random_state=42, stratify=y_encoded
    )
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")

    # 3. Preprocessing Pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
        ]
    )

    # 4. Compare Models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=6, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42),
        'XGBoost': xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42, eval_metric='mlogloss')
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    evaluation_results = {}
    fitted_pipelines = {}

    print("\n" + "="*80)
    print(f"{'Model':<22} | {'Train Acc':<10} | {'5-Fold CV Acc':<14} | {'Test Acc':<10} | {'Macro F1':<10}")
    print("="*80)

    best_model_name = None
    best_test_f1 = -1.0

    for name, clf in models.items():
        pipe = Pipeline([
            ('prep', preprocessor),
            ('clf', clf)
        ])
        
        # Fit on training data
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        train_preds = pipe.predict(X_train)
        test_preds = pipe.predict(X_test)

        train_acc = accuracy_score(y_train, train_preds)
        test_acc = accuracy_score(y_test, test_preds)
        
        # Cross-validation on training fold to prevent leakage
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=skf, scoring='accuracy')
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()

        macro_prec = precision_score(y_test, test_preds, average='macro', zero_division=0)
        macro_rec = recall_score(y_test, test_preds, average='macro', zero_division=0)
        macro_f1 = f1_score(y_test, test_preds, average='macro', zero_division=0)
        weighted_f1 = f1_score(y_test, test_preds, average='weighted', zero_division=0)

        cm = confusion_matrix(y_test, test_preds).tolist()
        cls_report = classification_report(y_test, test_preds, target_names=classes, output_dict=True, zero_division=0)

        evaluation_results[name] = {
            'train_accuracy': round(float(train_acc), 4),
            'cv_mean_accuracy': round(float(cv_mean), 4),
            'cv_std': round(float(cv_std), 4),
            'test_accuracy': round(float(test_acc), 4),
            'macro_precision': round(float(macro_prec), 4),
            'macro_recall': round(float(macro_rec), 4),
            'macro_f1': round(float(macro_f1), 4),
            'weighted_f1': round(float(weighted_f1), 4),
            'confusion_matrix': cm,
            'classification_report': cls_report
        }

        print(f"{name:<22} | {train_acc*100:6.2f}%    | {cv_mean*100:5.2f}% ± {cv_std*100:4.2f}% | {test_acc*100:6.2f}%    | {macro_f1*100:6.2f}%")

        if macro_f1 > best_test_f1:
            best_test_f1 = macro_f1
            best_model_name = name

    print("="*80)
    print(f"\nBest Performing Model: {best_model_name} (Test Macro F1: {best_test_f1*100:.2f}%)")

    best_pipeline = fitted_pipelines[best_model_name]

    # Save artifacts
    model_save_path = os.path.join('models', 'model.pkl')
    preprocessor_save_path = os.path.join('models', 'preprocessor.pkl')
    label_encoder_save_path = os.path.join('models', 'label_encoder.pkl')
    metrics_save_path = os.path.join('models', 'model_metrics.json')
    meta_save_path = os.path.join('models', 'feature_metadata.json')

    # Save pipeline components
    joblib.dump(best_pipeline.named_steps['clf'], model_save_path)
    joblib.dump(best_pipeline.named_steps['prep'], preprocessor_save_path)
    joblib.dump(le, label_encoder_save_path)
    # Also save full end-to-end pipeline for convenience
    joblib.dump(best_pipeline, os.path.join('models', 'full_pipeline.pkl'))

    # Metadata for form validation and user inputs
    feature_meta = {
        'numerical_features': num_cols,
        'categorical_features': cat_cols,
        'target_classes': classes,
        'valid_platforms': sorted(df['Platform'].unique().tolist()),
        'valid_genders': sorted(df['Gender'].unique().tolist()),
        'best_model': best_model_name,
        'feature_ranges': {
            col: {
                'min': float(df[col].min()),
                'max': float(df[col].max()),
                'mean': round(float(df[col].mean()), 2),
                'median': round(float(df[col].median()), 2)
            }
            for col in num_cols
        }
    }

    with open(metrics_save_path, 'w') as f:
        json.dump({
            'best_model': best_model_name,
            'target_name': 'Dominant_Emotion (User Behavior & Emotional State)',
            'classes': classes,
            'model_comparisons': evaluation_results
        }, f, indent=4)

    with open(meta_save_path, 'w') as f:
        json.dump(feature_meta, f, indent=4)

    print(f"\nArtifacts successfully saved:")
    print(f"  - {model_save_path}")
    print(f"  - {preprocessor_save_path}")
    print(f"  - {label_encoder_save_path}")
    print(f"  - {metrics_save_path}")
    print(f"  - {meta_save_path}")

    # Display Best Model Detail Report
    best_metrics = evaluation_results[best_model_name]
    print(f"\nDetailed Performance Report for {best_model_name}:")
    print(f"  Test Accuracy:     {best_metrics['test_accuracy']*100:.2f}%")
    print(f"  Macro Precision:   {best_metrics['macro_precision']*100:.2f}%")
    print(f"  Macro Recall:      {best_metrics['macro_recall']*100:.2f}%")
    print(f"  Macro F1-Score:    {best_metrics['macro_f1']*100:.2f}%")
    print(f"  Weighted F1-Score: {best_metrics['weighted_f1']*100:.2f}%")
    print("\nClass-wise breakdown:")
    for cls in classes:
        metrics = best_metrics['classification_report'][cls]
        print(f"  {cls:<12} | Precision: {metrics['precision']*100:5.1f}% | Recall: {metrics['recall']*100:5.1f}% | F1: {metrics['f1-score']*100:5.1f}% | Support: {metrics['support']}")

if __name__ == '__main__':
    run_pipeline()
