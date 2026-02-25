# ==============================================
# Complete Standalone Version: SpO₂ Traditional Model Prediction Code Based on R Ratio (Strictly Replicate Print Format)
# Function: Only use R column features + Exactly the same in-fold detailed print format + Identical output layout + Parameter count calculation
# ==============================================
import pandas as pd
import numpy as np
import os
import warnings
import joblib
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr

# Ignore warnings to ensure clean output
warnings.filterwarnings('ignore')

# -------------------------- 1. Global Configuration (Consistent with Machine Learning Version) --------------------------
DATA_PATH = r'D:\PyCharm_project\pythonProject\sel_fea\selected_fea_finger_dataset.csv'
MODEL_DIR = r'D:\PyCharm_project\pythonProject\models'
RESULT_DIR = r'D:\PyCharm_project\pythonProject\results'
RANDOM_STATE = 42
SQI_THRESHOLD = 0
R_COLUMN = 'R'  # Please confirm R ratio column name
SPO2_COLUMN = 'SpO2'

# -------------------------- New: Core Function for Parameter Count Calculation --------------------------
def count_model_params(model):
    """
    Universal model parameter count statistics function, adapted for Linear Regression/Tree models, etc.
    :param model: Trained sklearn model
    :return: Total number of parameters (float, unified unit as K, easy to compare with ETR)
    """
    if isinstance(model, LinearRegression):
        # Linear regression parameters: coefficients(weights) + intercept
        coef_num = len(model.coef_) if model.coef_ is not None else 0
        intercept_num = 1 if model.fit_intercept else 0  # Count intercept only when fit_intercept=True
        total_params = coef_num + intercept_num
        return total_params / 1000  # Convert to K unit (align with ETR's 3045.746 K format)
    else:
        # Reserved for expansion of other models (e.g., tree models)
        return 0.0

# -------------------------- 2. Core Function Definitions (Identical to Machine Learning Version) --------------------------
def get_stratify_label(spo2):
    if spo2 <= 90:
        return 0  # Hypoxic zone (70-90%)
    elif spo2 <= 95:
        return 1  # Sub-normal zone (90-95%)
    else:
        return 2  # Normal zone (95-100%)

def evaluate_model(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    pcc, _ = pearsonr(y_true, y_pred)
    return {
        'MAE': round(mae, 3), 'RMSE': round(rmse, 3),
        'R2': round(r2, 3), 'PCC': round(pcc, 3)
    }

def evaluate_by_spo2_interval(y_true, y_pred):
    intervals = {
        'Hypoxemia (70-90)': (y_true >= 70) & (y_true <= 90),
        'Sub-normal (90-95)': (y_true > 90) & (y_true <= 95),
        'Normoxia (95-100)': (y_true > 95) & (y_true <= 100)
    }
    interval_metrics = {}
    for name, mask in intervals.items():
        if np.sum(mask) > 0:
            interval_metrics[name] = evaluate_model(y_true[mask], y_pred[mask])
        else:
            interval_metrics[name] = 'No samples'
    return interval_metrics

# -------------------------- 3. Main Process Execution (Strictly Replicate Print Format + Parameter Count Output) --------------------------
if __name__ == '__main__':
    # 3.1 Create save directories
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    # 3.2 Data Loading and Preprocessing
    df = pd.read_csv(DATA_PATH)
    required_columns = [R_COLUMN, SPO2_COLUMN, 'red_SQI', 'ir_SQI']
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Required columns are missing in the data: {missing_cols}, please check if column names are correct!")

    df = df.dropna(subset=[R_COLUMN, SPO2_COLUMN, 'red_SQI', 'ir_SQI'])
    df = df[(df['red_SQI'] >= SQI_THRESHOLD) & (df['ir_SQI'] >= SQI_THRESHOLD)]
    df = df[[R_COLUMN, SPO2_COLUMN]]

    # Balance samples in each interval
    low_df = df[df[SPO2_COLUMN] <= 90]
    mid_low_df = df[(df[SPO2_COLUMN] > 90) & (df[SPO2_COLUMN] <= 95)]
    high_df = df[df[SPO2_COLUMN] > 95]
    num_low = min(len(low_df), len(mid_low_df), len(high_df))
    low_df = low_df.sample(n=num_low, random_state=RANDOM_STATE)
    mid_low_df = mid_low_df.sample(n=num_low, random_state=RANDOM_STATE)
    high_df = high_df.sample(n=num_low, random_state=RANDOM_STATE)
    # all_df = pd.concat([low_df, mid_low_df, high_df], axis=0)
    all_df = df

    # Split features and target
    features = all_df[[R_COLUMN]]
    target = all_df[SPO2_COLUMN]
    feature_names = [R_COLUMN]

    # Stratified split of training/test sets
    stratify_labels = target.apply(get_stratify_label)
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=RANDOM_STATE,
        stratify=stratify_labels
    )

    # Feature scaling
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3.3 Model Initialization and Cross-Validation Configuration
    r_ratio_model = LinearRegression()  # Default fit_intercept=True, intercept term included in parameter statistics
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_stratify_labels = y_train.apply(get_stratify_label)
    sample_weights = np.where(train_stratify_labels == 0, 1, 1)

    # ====================== Core: Strictly Replicate Print Format ======================
    print(f"\n{'=' * 50}")
    print(f"Training and Evaluating: R Ratio Model (LinearRegression)")
    print(f"{'=' * 50}")

    # Print optimal hyperparameters (consistent with machine learning model format)
    print(f"Best Hyperparameters: {{}}")

    # Calculate 5-Fold CV Mean MAE first (for printing)
    cv_mae_all = -cross_val_score(
        r_ratio_model, X_train_scaled, y_train,
        cv=kf, scoring='neg_mean_absolute_error',
        fit_params={'sample_weight': sample_weights}
    )
    cv_mae_mean = round(cv_mae_all.mean(), 3)
    print(f"5-Fold CV Mean MAE: {cv_mae_mean}")

    # 3.4 Detailed Evaluation per Fold (Exact format replication)
    print(f"\n--- 5-Fold CV Detailed Metrics (Each Fold + Statistics) ---")
    fold_metrics = {
        'overall': [],
        'Hypoxemia (70-90)': [],
        'Sub-normal (90-95)': [],
        'Normoxia (95-100)': []
    }

    # Train per fold and print detailed metrics
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_train_scaled), 1):
        # In-fold data split
        X_fold_train = X_train_scaled[train_idx]
        X_fold_val = X_train_scaled[val_idx]
        y_fold_train = y_train.iloc[train_idx]
        y_fold_val = y_train.iloc[val_idx]

        # In-fold sample weights
        fold_train_labels = y_fold_train.apply(get_stratify_label)
        fold_sample_weights = np.where(fold_train_labels == 0, 1, 1)

        # In-fold training
        r_ratio_model.fit(X_fold_train, y_fold_train, sample_weight=fold_sample_weights)

        # In-fold prediction and evaluation
        y_fold_pred = r_ratio_model.predict(X_fold_val)
        fold_overall = evaluate_model(y_fold_val, y_fold_pred)
        fold_interval = evaluate_by_spo2_interval(y_fold_val, y_fold_pred)

        # Store in-fold metrics
        fold_metrics['overall'].append(fold_overall)
        for interval in fold_interval.keys():
            if isinstance(fold_interval[interval], dict):
                fold_metrics[interval].append(fold_interval[interval])

        # Print in-fold detailed metrics (Exact format replication)
        print(f"\nFold {fold_idx} - Overall: {fold_overall}")
        for interval, metrics in fold_interval.items():
            print(f"Fold {fold_idx} - {interval}: {metrics}")

    # 3.5 Print 5-Fold Statistics (Mean ± Standard Deviation, Exact format replication)
    print(f"\n--- 5-Fold CV Statistics (Mean ± Std) ---")
    for metric_type, metrics_list in fold_metrics.items():
        if len(metrics_list) == 0:
            continue
        mae_vals = [m['MAE'] for m in metrics_list]
        rmse_vals = [m['RMSE'] for m in metrics_list]
        r2_vals = [m['R2'] for m in metrics_list]
        pcc_vals = [m['PCC'] for m in metrics_list]

        mae_mean, mae_std = round(np.mean(mae_vals), 3), round(np.std(mae_vals), 3)
        rmse_mean, rmse_std = round(np.mean(rmse_vals), 3), round(np.std(rmse_vals), 3)
        r2_mean, r2_std = round(np.mean(r2_vals), 3), round(np.std(r2_vals), 3)
        pcc_mean, pcc_std = round(np.mean(pcc_vals), 3), round(np.std(pcc_vals), 3)

        print(f"{metric_type}:")
        print(f"  MAE: {mae_mean} ± {mae_std} | RMSE: {rmse_mean} ± {rmse_std}")
        print(f"  R2: {r2_mean} ± {r2_std} | PCC: {pcc_mean} ± {pcc_std}")

    # 3.6 5-Fold CV Summary (Exact format replication)
    cv_mae = round(cv_mae_all.mean(), 3)
    cv_rmse = round(-cross_val_score(
        r_ratio_model, X_train_scaled, y_train,
        cv=kf, scoring='neg_root_mean_squared_error',
        fit_params={'sample_weight': sample_weights}
    ).mean(), 3)
    cv_r2 = round(cross_val_score(
        r_ratio_model, X_train_scaled, y_train,
        cv=kf, scoring='r2',
        fit_params={'sample_weight': sample_weights}
    ).mean(), 3)

    print(f"\n5-Fold CV Summary - MAE: {cv_mae:.3f}, RMSE: {cv_rmse:.3f}, R2: {cv_r2:.3f}")

    # 3.7 Test Set Evaluation (Exact format replication)
    y_pred = r_ratio_model.predict(X_test_scaled)
    test_overall_metrics = evaluate_model(y_test, y_pred)
    test_interval_metrics = evaluate_by_spo2_interval(y_test, y_pred)

    print(f"\nTest Set Overall Metrics: {test_overall_metrics}")
    print("Test Set Metrics by SpO2 Interval (Your Original Stratification):")
    for interval, metrics in test_interval_metrics.items():
        print(f"  {interval}: {metrics}")

    # -------------------------- New: Calculate and Print Parameter Count --------------------------
    model_params_k = count_model_params(r_ratio_model)
    print(f"\n--- Model Parameter Count ---")
    print(f"Linear Regression (R Ratio Model) Total Parameters: {model_params_k:.6f} K")
    print(f"  - Number of Feature Weights: {len(r_ratio_model.coef_)} (1 weight corresponding to R ratio feature)")
    print(f"  - Number of Intercept Terms: {1 if r_ratio_model.fit_intercept else 0} (fit_intercept={r_ratio_model.fit_intercept})")
    print(f"  - Total Parameters (Original): {len(r_ratio_model.coef_) + (1 if r_ratio_model.fit_intercept else 0)} (Converted to K unit: ÷1000)")

    # 3.8 Save Model and Results (Add parameter count to result dictionary)
    all_model_results = {
        'R Ratio Model (LinearRegression)': {
            'cv_fold_metrics': fold_metrics,
            'cv_metrics': {'MAE': cv_mae, 'RMSE': cv_rmse, 'R2': cv_r2},
            'test_overall': test_overall_metrics,
            'test_interval': test_interval_metrics,
            'best_estimator': r_ratio_model,
            'model_coef': {'slope': r_ratio_model.coef_[0], 'intercept': r_ratio_model.intercept_},
            'model_params_k': model_params_k  # New: Save parameter count (K unit)
        }
    }

    # Optimal model related (format alignment)
    best_rmse = test_overall_metrics['RMSE']
    best_model_name = 'R Ratio Model (LinearRegression)'

    # Save files
    joblib.dump(r_ratio_model, os.path.join(MODEL_DIR, 'best_r_ratio_spo2_model.joblib'))
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'r_ratio_robust_scaler.joblib'))
    joblib.dump(feature_names, os.path.join(MODEL_DIR, 'r_ratio_feature_names.joblib'))
    joblib.dump(all_model_results, os.path.join(RESULT_DIR, 'all_r_ratio_model_results.joblib'))

    # 3.9 Final Summary Print (Exact format replication + Parameter count)
    print(f"\n{'=' * 60}")
    print(f"Best Model Selected: {best_model_name} (Test Set RMSE: {best_rmse:.3f})")
    print(f"Model Params (K): {model_params_k:.6f}")  # New: Print parameter count in summary
    print(f"{'=' * 60}")

    print("\n=== Model Performance Summary (Test Set RMSE/MAE) ===")
    for model_name, res in all_model_results.items():
        hypoxemia_rmse = res['test_interval']['Hypoxemia (70-90)']['RMSE'] if isinstance(
            res['test_interval']['Hypoxemia (70-90)'], dict) else 'N/A'
        print(
            f"{model_name:22s} | Overall RMSE: {res['test_overall']['RMSE']:.3f} | Hypoxemia (70-90) RMSE: {hypoxemia_rmse}")

    print(f"\nAll files saved successfully to:")
    print(f"  Model dir: {MODEL_DIR}")
    print(f"  Result dir: {RESULT_DIR}")