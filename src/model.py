from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import joblib
import os
import json


def train_random_forest(df, output_path, hyperparameter_tuning=False):
    """Enhanced Random Forest training with comprehensive evaluation."""
    print("🤖 Training Random Forest model...")
    
    target = df.columns[-1]
    X = df.drop(columns=[target])
    y = df[target]
    
    # Basic dataset info
    print(f"Features: {list(X.columns)}")
    print(f"Target: {target}")
    print(f"Classes: {y.unique()}")
    print(f"Class distribution: {y.value_counts().to_dict()}")
    
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    if len(categorical_cols) > 0:
        X = pd.get_dummies(X, drop_first=False)
    min_class_count = y.value_counts().min()
    stratify_input = y if min_class_count >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_input
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Hyperparameter tuning (optional)
    safe_cv = 5 if min_class_count >= 5 else (min_class_count if min_class_count >= 2 else None)
    if hyperparameter_tuning and safe_cv is not None:
        print("🔍 Performing hyperparameter tuning...")
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        rf = RandomForestClassifier(random_state=42)
        grid_search = GridSearchCV(rf, param_grid, cv=safe_cv, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        model = grid_search.best_estimator_
        print(f"Best parameters: {grid_search.best_params_}")
    else:
        # Use good default parameters
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    
    # Train model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test) if len(model.classes_) == 2 else None
    
    # Calculate metrics
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    
    # Cross-validation for robust evaluation
    if safe_cv is not None:
        cv_scores = cross_val_score(model, X, y, cv=safe_cv, scoring='accuracy')
        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())
    else:
        cv_scores = np.array([])
        cv_mean = float('nan')
        cv_std = float('nan')
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # Additional metrics for binary classification
    additional_metrics = {}
    if len(model.classes_) == 2 and y_pred_proba is not None:
        additional_metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba[:, 1])
    
    # Save model and artifacts
    os.makedirs(output_path, exist_ok=True)
    
    # Save model
    model_path = os.path.join(output_path, "rf_model.joblib")
    joblib.dump(model, model_path)
    
    # Save feature importance
    fi_path = os.path.join(output_path, "feature_importance.csv")
    feature_importance.to_csv(fi_path, index=False)
    
    # Save detailed report
    results = {
        'model': model,
        'accuracy': acc,
        'cv_accuracy_mean': cv_mean,
        'cv_accuracy_std': cv_std,
        'classification_report': report,
        'confusion_matrix': cm,
        'feature_importance': feature_importance,
        'model_path': model_path,
        'feature_importance_path': fi_path,
        'additional_metrics': additional_metrics,
        'training_info': {
            'n_samples': len(df),
            'n_features': len(X.columns),
            'n_classes': len(model.classes_),
            'train_size': len(X_train),
            'test_size': len(X_test),
            'hyperparameter_tuning': hyperparameter_tuning and safe_cv is not None,
            'safe_cv': safe_cv
        }
    }
    
    # Save results summary
    summary_path = os.path.join(output_path, "model_summary.json")
    summary_data = {
        'accuracy': float(acc),
        'cv_accuracy_mean': cv_mean,
        'cv_accuracy_std': cv_std,
        'n_features': len(X.columns),
        'n_classes': len(model.classes_),
        'feature_importance_top_10': feature_importance.head(10).to_dict('records'),
        'additional_metrics': {k: float(v) for k, v in additional_metrics.items()}
    }
    
    with open(summary_path, 'w') as f:
        json.dump(summary_data, f, indent=2)
    
    print(f"✅ Model training completed!")
    print(f"Accuracy: {acc*100:.2f}%")
    print(f"CV Accuracy: {cv_mean*100 if not np.isnan(cv_mean) else float('nan'):.2f}% ± {cv_std*100 if not np.isnan(cv_std) else float('nan'):.2f}%")
    
    results['feature_names'] = list(X.columns)
    return results


def predict_with_model(model_path, new_data):
    """Load trained model and make predictions on new data."""
    try:
        model = joblib.load(model_path)
        predictions = model.predict(new_data)
        probabilities = model.predict_proba(new_data) if hasattr(model, 'predict_proba') else None
        
        return {
            'predictions': predictions,
            'probabilities': probabilities,
            'classes': model.classes_
        }
    except Exception as e:
        raise Exception(f"Error loading model or making predictions: {e}")


def get_model_interpretations(model, feature_names, top_n=10):
    """Get model interpretations and feature explanations."""
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return {
        'top_features': feature_importance.head(top_n),
        'feature_importance': feature_importance,
        'model_params': model.get_params()
    }


def create_model_performance_report(results):
    """Create a comprehensive text report of model performance."""
    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("BIOMARKER CLASSIFICATION MODEL REPORT")
    report_lines.append("=" * 60)
    
    # Basic metrics
    report_lines.append(f"\nModel Performance:")
    report_lines.append(f"- Test Accuracy: {results['accuracy']*100:.2f}%")
    report_lines.append(f"- Cross-Validation Accuracy: {results['cv_accuracy_mean']*100:.2f}% ± {results['cv_accuracy_std']*100:.2f}%")
    
    # Additional metrics
    if results['additional_metrics']:
        for metric, value in results['additional_metrics'].items():
            report_lines.append(f"- {metric.upper()}: {value:.4f}")
    
    # Dataset info
    info = results['training_info']
    report_lines.append(f"\nDataset Information:")
    report_lines.append(f"- Total samples: {info['n_samples']}")
    report_lines.append(f"- Features: {info['n_features']}")
    report_lines.append(f"- Classes: {info['n_classes']}")
    report_lines.append(f"- Training samples: {info['train_size']}")
    report_lines.append(f"- Test samples: {info['test_size']}")
    
    # Feature importance
    report_lines.append(f"\nTop 10 Feature Importance:")
    for _, row in results['feature_importance'].head(10).iterrows():
        report_lines.append(f"- {row['feature']}: {row['importance']:.4f}")
    
    # Classification report
    report_lines.append(f"\nDetailed Classification Report:")
    class_report = results['classification_report']
    for class_name in class_report:
        if class_name in ['accuracy', 'macro avg', 'weighted avg']:
            continue
        metrics = class_report[class_name]
        report_lines.append(f"\nClass {class_name}:")
        report_lines.append(f"  Precision: {metrics['precision']:.3f}")
        report_lines.append(f"  Recall: {metrics['recall']:.3f}")
        report_lines.append(f"  F1-score: {metrics['f1-score']:.3f}")
        report_lines.append(f"  Support: {metrics['support']}")
    
    # Average metrics
    if 'macro avg' in class_report:
        macro = class_report['macro avg']
        report_lines.append(f"\nMacro Average:")
        report_lines.append(f"  Precision: {macro['precision']:.3f}")
        report_lines.append(f"  Recall: {macro['recall']:.3f}")
        report_lines.append(f"  F1-score: {macro['f1-score']:.3f}")
    
    return "\n".join(report_lines)
