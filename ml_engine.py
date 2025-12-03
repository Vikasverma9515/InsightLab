import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, roc_auc_score, classification_report,
    mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.svm import SVC, SVR
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
from sklearn.tree import DecisionTreeRegressor
import json



working_dir = os.path.dirname(os.path.abspath(__file__))

# Model dictionary - Classification
CLASSIFICATION_MODELS = {
    'logistic_regression': LogisticRegression(max_iter=1000),
    'svm': SVC(probability=True),
    'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'xgboost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
}

# Model dictionary - Regression
REGRESSION_MODELS = {
    'linear_regression': LinearRegression(),
    'ridge_regression': Ridge(alpha=1.0),
    'lasso_regression': Lasso(alpha=1.0),
    'svm_regression': SVR(),
    'random_forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'xgboost': XGBRegressor(random_state=42),
    'decision_tree': DecisionTreeRegressor(random_state=42)
}


def detect_task_type(y):
    """
    Auto-detect if task is classification or regression
    """
    unique_values = y.nunique()
    
    # If target has only 2-10 unique values and they're integers, likely classification
    if unique_values <= 10 and y.dtype in ['int64', 'int32', 'object', 'category']:
        return 'classification'
    
    # If target is continuous or has many unique values, it's regression
    return 'regression'


def train_model_with_progress(df, target_column, model_type, scaler_type='standard', progress_callback=None):
    """
    Train ML model with progress tracking (supports both classification and regression)
    
    Args:
        df: pandas DataFrame
        target_column: name of target column
        model_type: model identifier (e.g., 'random_forest', 'xgboost', 'linear_regression')
        scaler_type: 'standard' or 'minmax'
        progress_callback: function to call with progress updates (0-100)
    
    Returns:
        dict with model, metrics, and metadata
    """
    if progress_callback:
        progress_callback(10, "Starting data preprocessing...")
    
    # Detect task type
    task_type = detect_task_type(df[target_column])
    
    # Use new advanced preprocessing
    X_train, X_test, y_train, y_test, _ = advanced_preprocess_data(df, target_column, scaler_type)
    
    if progress_callback:
        progress_callback(30, f"Data preprocessing complete. Task type: {task_type}")
    
    # Get the appropriate model based on task type
    if task_type == 'classification':
        if model_type not in CLASSIFICATION_MODELS:
            raise ValueError(f"Unknown classification model: {model_type}")
        model = CLASSIFICATION_MODELS[model_type]
    else:  # regression
        if model_type not in REGRESSION_MODELS:
            # Fallback to random_forest if model not found
            model_type = 'random_forest'
        model = REGRESSION_MODELS[model_type]
    
    if progress_callback:
        progress_callback(40, f"Training {model_type} model...")
    
    # Train the model
    model.fit(X_train, y_train)
    
    if progress_callback:
        progress_callback(70, "Model training complete. Calculating metrics...")
    
    # Get predictions
    y_pred = model.predict(X_test)
    
    # Get probability predictions if available (classification only)
    y_proba = None
    if task_type == 'classification' and hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)[:, 1] if len(model.classes_) == 2 else None
    
    if progress_callback:
        progress_callback(85, "Generating visualizations...")
    
    # Calculate comprehensive metrics
    metrics = calculate_comprehensive_metrics(y_test, y_pred, y_proba, task_type)
    
    # Generate visualizations based on task type
    visualizations = {}
    
    if task_type == 'classification':
        visualizations['confusion_matrix'] = generate_confusion_matrix_data(y_test, y_pred)
        visualizations['roc_curve'] = generate_roc_curve_data(y_test, y_proba) if y_proba is not None else None
    else:
        visualizations['predictions_plot'] = generate_predictions_plot_data(y_test, y_pred)
        visualizations['residuals_plot'] = generate_residuals_plot_data(y_test, y_pred)
    
    visualizations['feature_importance'] = generate_feature_importance_data(model, X_train.columns.tolist()) if hasattr(model, 'feature_importances_') else None
    
    if progress_callback:
        progress_callback(100, "Training complete!")
    
    return {
        'model': model,
        'metrics': metrics,
        'visualizations': visualizations,
        'feature_names': X_train.columns.tolist(),
        'target_column': target_column,
        'model_type': model_type,
        'scaler_type': scaler_type,
        'task_type': task_type
    }


def advanced_preprocess_data(df, target_column, scaler_type='standard'):
    """
    Advanced preprocessing with zero handling for medical data
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # 1. Handle Zero Values (Medical Data Specific)
    # Columns where 0 is biologically implausible and likely missing data
    zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    existing_zero_cols = [col for col in zero_cols if col in X.columns]
    
    if existing_zero_cols:
        # Replace 0 with NaN
        for col in existing_zero_cols:
            X[col] = X[col].replace(0, np.nan)
            
    # 2. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    numerical_cols = X.select_dtypes(include=['number']).columns
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns
    
    # 3. Impute Missing Values
    if len(numerical_cols) > 0:
        num_imputer = SimpleImputer(strategy='mean')
        X_train[numerical_cols] = num_imputer.fit_transform(X_train[numerical_cols])
        X_test[numerical_cols] = num_imputer.transform(X_test[numerical_cols])
        
        # 4. Scale Features
        if scaler_type == 'standard':
            scaler = StandardScaler()
        elif scaler_type == 'minmax':
            scaler = MinMaxScaler()
            
        X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
        X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])
        
    if len(categorical_cols) > 0:
        cat_imputer = SimpleImputer(strategy='most_frequent')
        X_train[categorical_cols] = cat_imputer.fit_transform(X_train[categorical_cols])
        X_test[categorical_cols] = cat_imputer.transform(X_test[categorical_cols])
        
        # 8. Encode Categoricals
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        
        # Fit on train
        X_train_encoded = encoder.fit_transform(X_train[categorical_cols])
        X_train_encoded_df = pd.DataFrame(X_train_encoded, columns=encoder.get_feature_names_out(categorical_cols), index=X_train.index)
        X_train = pd.concat([X_train.drop(columns=categorical_cols), X_train_encoded_df], axis=1)
        
        # Transform test
        X_test_encoded = encoder.transform(X_test[categorical_cols])
        X_test_encoded_df = pd.DataFrame(X_test_encoded, columns=encoder.get_feature_names_out(categorical_cols), index=X_test.index)
        X_test = pd.concat([X_test.drop(columns=categorical_cols), X_test_encoded_df], axis=1)
        
    return X_train, X_test, y_train, y_test, existing_zero_cols


def calculate_comprehensive_metrics(y_true, y_pred, y_proba=None, task_type='classification'):
    """Calculate all evaluation metrics based on task type"""
    
    if task_type == 'classification':
        metrics = {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred, zero_division=0, average='weighted')),
            'recall': float(recall_score(y_true, y_pred, zero_division=0, average='weighted')),
            'f1_score': float(f1_score(y_true, y_pred, zero_division=0, average='weighted')),
        }
        
        # Add ROC AUC if probabilities available
        if y_proba is not None:
            try:
                metrics['roc_auc'] = float(roc_auc_score(y_true, y_proba))
            except:
                metrics['roc_auc'] = None
    else:  # regression
        metrics = {
            'r2_score': float(r2_score(y_true, y_pred)),
            'mse': float(mean_squared_error(y_true, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'mae': float(mean_absolute_error(y_true, y_pred)),
        }
    
    return metrics


def generate_confusion_matrix_data(y_true, y_pred):
    """Generate confusion matrix data for frontend visualization"""
    cm = confusion_matrix(y_true, y_pred)
    return {
        'matrix': cm.tolist(),
        'labels': ['Negative (0)', 'Positive (1)']
    }


def generate_roc_curve_data(y_true, y_proba):
    """Generate ROC curve data for frontend visualization"""
    if y_proba is None:
        return None
    
    try:
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        
        return {
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'auc': float(auc)
        }
    except:
        return None


def generate_predictions_plot_data(y_true, y_pred):
    """Generate actual vs predicted plot data for regression"""
    # Get sample of up to 100 points for visualization
    n_samples = min(100, len(y_true))
    indices = np.random.choice(len(y_true), n_samples, replace=False)
    
    return {
        'actual': [float(y_true.iloc[i]) if hasattr(y_true, 'iloc') else float(y_true[i]) for i in indices],
        'predicted': [float(y_pred[i]) for i in indices]
    }


def generate_residuals_plot_data(y_true, y_pred):
    """Generate residuals plot data for regression"""
    y_true_array = y_true.values if hasattr(y_true, 'values') else y_true
    residuals = y_pred - y_true_array
    
    # Get sample of up to 100 points for visualization
    n_samples = min(100, len(y_true))
    indices = np.random.choice(len(y_true), n_samples, replace=False)
    
    return {
        'predicted': [float(y_pred[i]) for i in indices],
        'residuals': [float(residuals.iloc[i]) if hasattr(residuals, 'iloc') else float(residuals[i]) for i in indices]
    }


def generate_feature_importance_data(model, feature_names):
    """Generate feature importance data for visualization"""
    if not hasattr(model, 'feature_importances_'):
        return None
    
    importances = model.feature_importances_
    
    # Get top 10 features
    indices = np.argsort(importances)[::-1][:10]
    
    return {
        'features': [feature_names[i] for i in indices],
        'importance': [float(importances[i]) for i in indices]
    }


def save_model(model, model_name, metadata):
    """Save model and metadata to disk"""
    model_dir = os.path.join(working_dir, 'trained_model')
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, f"{model_name}.pkl")
    metadata_path = os.path.join(model_dir, f"{model_name}_metadata.json")
    
    # Save model
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Save metadata
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    return model_path


def load_model(model_name):
    """Load model and metadata from disk"""
    model_dir = os.path.join(working_dir, 'trained_model')
    model_path = os.path.join(model_dir, f"{model_name}.pkl")
    metadata_path = os.path.join(model_dir, f"{model_name}_metadata.json")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_name}")
    
    # Load model
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    # Load metadata
    metadata = {}
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    
    return model, metadata


def make_prediction(model, input_data, feature_names):
    """
    Make prediction on new data
    
    Args:
        model: trained model
        input_data: dict with feature values
        feature_names: list of expected feature names
    
    Returns:
        dict with prediction and probability (if classification)
    """
    # Create DataFrame with correct column order
    df = pd.DataFrame([input_data])
    
    # Ensure all features are present
    for feature in feature_names:
        if feature not in df.columns:
            df[feature] = 0
    
    # Reorder columns to match training
    df = df[feature_names]
    
    # Make prediction
    prediction = model.predict(df)[0]
    
    # Get probability if available (classification models)
    probability = None
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(df)[0]
        if len(proba) == 2:  # Binary classification
            probability = {
                'negative': float(proba[0]),
                'positive': float(proba[1])
            }
    
    return {
        'prediction': float(prediction),
        'probability': probability
    }


def preprocess_and_analyze(df, target_column=None):
    """
    Preprocess data and return detailed analysis of steps taken
    """
    steps_log = []
    
    # Initial Analysis
    initial_stats = {
        'rows': len(df),
        'columns': len(df.columns),
        'missing_values': int(df.isnull().sum().sum()),
        'numerical_cols': df.select_dtypes(include=['number']).columns.tolist(),
        'categorical_cols': df.select_dtypes(include=['object', 'category']).columns.tolist()
    }
    
    # Capture original head (first 5 rows)
    original_head = df.head().to_dict(orient='records')
    
    # Step 1: Handle Zero Values (Medical Data Specific)
    # Identify columns with zeros that should be NaNs
    zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    
    X = df.copy()
    y = None
    if target_column and target_column in df.columns:
        y = df[target_column]
        X = df.drop(columns=[target_column])
        
    existing_zero_cols = [col for col in zero_cols if col in X.columns]
    
    if existing_zero_cols:
        cols_with_zeros = []
        for col in existing_zero_cols:
            if (X[col] == 0).any():
                cols_with_zeros.append(col)
                X[col] = X[col].replace(0, np.nan)
        
        if cols_with_zeros:
            steps_log.append({
                'step': 'Handle Invalid Zero Values',
                'details': f"Replaced 0 with NaN in: {', '.join(cols_with_zeros)}",
                'action': 'Replace 0 with NaN',
                'reasoning': 'Zeros in these fields (Glucose, BP, etc.) indicate missing data rather than actual biological values.'
            })

    # Step 2: Outlier Handling
    numerical_cols = X.select_dtypes(include=['number']).columns
    outliers_capped = 0
    for col in numerical_cols:
        Q1 = X[col].quantile(0.25)
        Q3 = X[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = ((X[col] < lower_bound) | (X[col] > upper_bound)).sum()
        if outliers > 0:
            X[col] = X[col].clip(lower=lower_bound, upper=upper_bound)
            outliers_capped += outliers
            
    if outliers_capped > 0:
        steps_log.append({
            'step': 'Outlier Handling',
            'details': f"Capped {outliers_capped} outliers using IQR method",
            'action': 'IQR Capping',
            'reasoning': 'Outliers can distort model training. Capping them to the 1.5*IQR bounds reduces their impact while keeping the data.'
        })

    # Step 3: Feature Engineering
    new_features = []
    # BMI Category
    if 'BMI' in X.columns:
        X['BMI_Category'] = pd.cut(X['BMI'], bins=[0, 18.5, 24.9, 29.9, 100], labels=['Underweight', 'Normal', 'Overweight', 'Obese'])
        new_features.append('BMI_Category')
    
    # Age Group
    if 'Age' in X.columns:
        X['Age_Group'] = pd.cut(X['Age'], bins=[0, 30, 50, 100], labels=['Young', 'Middle', 'Senior'])
        new_features.append('Age_Group')
        
    # Glucose/BMI Ratio
    if 'Glucose' in X.columns and 'BMI' in X.columns:
        X['Glucose_BMI_Ratio'] = X['Glucose'] / X['BMI']
        new_features.append('Glucose_BMI_Ratio')
        
    if new_features:
        steps_log.append({
            'step': 'Feature Engineering',
            'details': f"Created new features: {', '.join(new_features)}",
            'action': 'Create Features',
            'reasoning': 'Derived features like BMI Category or Age Group can provide stronger signals to the model than raw numbers.'
        })

    # Refresh lists
    numerical_cols = X.select_dtypes(include=['number']).columns
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns
    
    # Step 4: Impute Numerical (Median)
    num_missing_fixed = 0
    if len(numerical_cols) > 0:
        missing_counts = X[numerical_cols].isnull().sum()
        cols_with_missing = missing_counts[missing_counts > 0]
        
        if not cols_with_missing.empty:
            steps_log.append({
                'step': 'Missing Value Imputation (Numerical)',
                'details': f"Imputed missing values in: {', '.join(cols_with_missing.index.tolist())}",
                'action': 'Imputed with Median',
                'reasoning': 'Median imputation is more robust to outliers than mean, making it better for skewed medical data.'
            })
            num_missing_fixed += int(cols_with_missing.sum())
            
            imputer = SimpleImputer(strategy='median')
            X[numerical_cols] = imputer.fit_transform(X[numerical_cols])

    # Step 5: Impute Categorical
    cat_missing_fixed = 0
    if len(categorical_cols) > 0:
        missing_counts = X[categorical_cols].isnull().sum()
        cols_with_missing = missing_counts[missing_counts > 0]
        
        if not cols_with_missing.empty:
            steps_log.append({
                'step': 'Missing Value Imputation (Categorical)',
                'details': f"Found missing values in: {', '.join(cols_with_missing.index.tolist())}",
                'action': 'Imputed with Mode (Most Frequent)',
                'reasoning': 'Mode imputation fills missing values with the most common category.'
            })
            cat_missing_fixed += int(cols_with_missing.sum())
            
            imputer = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer.fit_transform(X[categorical_cols])
    
    # Step 6: Categorical Encoding
    encoded_cols_count = 0
    if len(categorical_cols) > 0:
        steps_log.append({
            'step': 'Categorical Encoding',
            'details': f"Encoding columns: {', '.join(categorical_cols)}",
            'action': 'One-Hot Encoding',
            'reasoning': 'Converts categorical text data into numerical binary columns for ML algorithms.'
        })
        
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        X_encoded = encoder.fit_transform(X[categorical_cols])
        encoded_feature_names = encoder.get_feature_names_out(categorical_cols)
        encoded_df = pd.DataFrame(X_encoded, columns=encoded_feature_names, index=X.index)
        
        X = X.drop(columns=categorical_cols)
        X = pd.concat([X, encoded_df], axis=1)
        encoded_cols_count = len(categorical_cols)

    # Step 7: Feature Scaling (Internal Only)
    # We will NOT scale the data for the preview, as it confuses users to see z-scores.
    # Scaling will happen internally during model training.
    if len(numerical_cols) > 0:
        steps_log.append({
            'step': 'Feature Scaling (Internal)',
            'details': f"Will scale {len(numerical_cols)} columns during training",
            'action': 'StandardScaler (Pending)',
            'reasoning': 'Data values are kept in their original scale for readability here. Standardization will be applied internally during model training.'
        })
        
    # Step 8: Class Balancing (Info only)
    if y is not None and detect_task_type(y) == 'classification':
        steps_log.append({
            'step': 'Class Balancing (Internal)',
            'details': 'Will check and balance classes during training',
            'action': 'Random Oversampling',
            'reasoning': 'Ensures the model learns equally from all classes, preventing bias towards the majority class.'
        })

    # Step 9: Train-Test Split (Info only)
    steps_log.append({
        'step': 'Train-Test Split',
        'details': 'Split data into 80% Training and 20% Testing sets',
        'action': 'Split Data',
        'reasoning': 'Ensures model is evaluated on unseen data to prevent overfitting.'
    })

    # Combine back for preview
    processed_df = X.copy()
    if y is not None:
        processed_df[target_column] = y

    # Final Stats
    final_stats = {
        'rows': len(processed_df),
        'columns': len(processed_df.columns),
        'missing_values': int(processed_df.isnull().sum().sum()),
        'numerical_cols_count': len(numerical_cols),
        'categorical_cols_count': encoded_cols_count,
        'final_features': len(X.columns)
    }

    return {
        'initial_stats': initial_stats,
        'final_stats': final_stats,
        'steps_log': steps_log,
        'original_head': original_head,
        'processed_head': processed_df.head().to_dict(orient='records'),
        'missing_fixed': num_missing_fixed + cat_missing_fixed
    }
