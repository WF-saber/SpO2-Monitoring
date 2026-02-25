import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, KFold
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
from scipy.stats import pearsonr
import os
import time  # New: Dependency for inference time statistics
# New: Statistical significance tests (paired t-test + Wilcoxon, using RMSE as core metric)
from scipy.stats import ttest_rel, wilcoxon
import warnings
warnings.filterwarnings('ignore', message="X does not have valid feature names, but")

# -------------------------- New: Efficiency Metric Calculation Functions --------------------------
def count_model_params(model):
    """Count trainable parameters of machine learning models (adapted for tree models/KNN)"""
    total_params = 0
    # Tree models (ExtraTrees/RandomForest/DecisionTree)
    if hasattr(model, 'estimators_'):
        # Ensemble tree models (ExtraTrees/RandomForest)
        for estimator in model.estimators_:
            total_params += estimator.tree_.node_count  # Use node count to represent parameters (tree models have no traditional weight parameters)
    elif hasattr(model, 'tree_'):
        # Single decision tree
        total_params = model.tree_.node_count
    # KNN model (no training parameters, return 0)
    elif isinstance(model, KNeighborsRegressor):
        total_params = 0
    else:
        total_params = 0
    return round(total_params / 1000, 3)  # Convert to thousands (K) for easy comparison

def measure_inference_time(model, X_sample, repeat=100):
    """Measure single-sample inference time of machine learning models (unit: ms)"""
    # Get single sample
    if isinstance(X_sample, pd.DataFrame):
        sample = X_sample.iloc[0:1, :].values
    else:
        sample = X_sample[0:1, :]
    # Warm-up
    for _ in range(10):
        model.predict(sample)
    # Formal measurement
    start_time = time.time()
    for _ in range(repeat):
        model.predict(sample)
    avg_time = (time.time() - start_time) / repeat * 1000  # Convert to ms
    return round(avg_time, 3)

# -------------------------- 1. Core Stratification Label Function (retains original 3-interval logic) --------------------------
def get_stratify_label(spo2):
    if spo2 <= 90:
        return 0  # Hypoxemia (70-90%)
    elif spo2 <= 95:
        return 1  # Sub-normal (90-95%)
    else:
        return 2  # Normoxia (95-100%)

# -------------------------- 2. Data Loading and Preprocessing (Optimization: RobustScaler for outlier resistance) --------------------------
df = pd.read_csv(r'D:\PyCharm_project\pythonProject\sel_fea\selected_fea_finger_dataset.csv')
# df = pd.read_csv('D:\PyCharm_project\pythonProject\location_dataset_SQI/finger_dataset.csv')
df = df.dropna(axis=1, how="any")
sqi_the = 0
df = df[(df['red_SQI'] >= sqi_the) & (df['ir_SQI'] >= sqi_the)]

# Balance data by sampling across 3 intervals (original logic)
low_df = df[df['SpO2'] <= 90]
mid_low_df = df[(df['SpO2'] > 90) & (df['SpO2'] <= 95)]
high_df = df[df['SpO2'] > 95]
num_low = min(len(low_df), len(mid_low_df), len(high_df))
low_df = low_df.sample(n=num_low, random_state=42)
mid_low_df = mid_low_df.sample(n=num_low, random_state=42)
high_df = high_df.sample(n=num_low, random_state=42)
# all_df = df
all_df = df.sample(frac=1/8, random_state=42) # Ablation data augmentation

# Feature and target column split
# features = all_df.drop(['SpO2', 'red_SQI', 'ir_SQI', 'name', 'location'], axis=1)
features = all_df.drop(['SpO2', 'red_SQI', 'ir_SQI'], axis=1)
target = all_df['SpO2']
feature_names = features.columns

# Generate stratification labels and split train/test sets stratification (ensure consistent 3-interval ratio)
stratify_labels = target.apply(get_stratify_label)
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42,
    stratify=stratify_labels
)

# Optimization: Replace with RobustScaler for PPG signal outlier resistance (e.g., motion artifacts), adapted for KNN model
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------- 3. Model and Hyperparameter Configuration (Core Optimization: Targeted tuning for 3 models) --------------------------
models = {
    'ExtraTreesRegressor': ExtraTreesRegressor(
        n_estimators=200,  # Improve fitting stability (original: 100)
        min_samples_split=4,  # Suppress overfitting (original: 2)
        min_samples_leaf=1,  # Enhance generalization ability (original: 1)
        max_depth=30,  # Limit tree depth to avoid overfitting
        random_state=42,
        n_jobs=-1  # Multi-threaded training for significant speedup
    ),
    # 'DecisionTreeRegressor': DecisionTreeRegressor(
    #     min_samples_split=4,  # Identical to ExtraTrees
    #     min_samples_leaf=2,  # Identical to ExtraTrees
    #     max_depth=30,  # Identical to ExtraTrees
    #     random_state=42  # Fixed random seed for reproducibility
    #     # No n_jobs needed (single tree has no multi-threading benefit)
    # ),
    # 'RandomForestRegressor': RandomForestRegressor(
    #     n_estimators=250,  # Slight increase (original: 225)
    #     min_samples_split=4,  # Increase split threshold (original: 3)
    #     min_samples_leaf=2,  # New: Avoid overfitting
    #     max_depth=25,  # New: Limit tree complexity
    #     random_state=42,
    #     n_jobs=-1  # Multi-threaded training
    # ),
    # 'KNeighborsRegressor': KNeighborsRegressor(
    #     n_neighbors=5,  # Increase neighbor count to reduce noise impact (original: 3)
    #     p=2,  # Euclidean distance for continuous PPG features (original: Manhattan distance p=1)
    #     weights="distance",  # Keep distance weighting (closer samples have higher weights)
    #     n_jobs=-1  # Multi-threaded speedup
    # )
}

# Remove redundant SVR, set parameter grid to empty
param_grids = {}

# -------------------------- 4. Evaluation Functions (retains original 3-interval evaluation logic, no modifications) --------------------------
def evaluate_model(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    pcc, _ = pearsonr(y_true, y_pred)
    return {
        'MAE': round(mae, 3), 'RMSE': round(rmse, 3),
        'R2': round(r2, 3), 'PCC': round(pcc, 3)
    }

# Evaluate performance by original 3 SpO2 intervals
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

# -------------------------- 5. Cross-Validation Configuration (KFold for regression tasks) --------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
train_stratify_labels = y_train.apply(get_stratify_label)
# Generate sample weights for hypoxemia interval (tree model-specific)
weights = 10
sample_weights = np.where(train_stratify_labels == 0, weights, 1)

all_model_results = {}
best_model = None
best_rmse = float('inf')  # Modification 1: Initialize optimal metric as RMSE (infinity)
best_model_name = ""
# New: Store efficiency metrics
model_efficiency = {}

# Automatically create save directories
model_dir = r'D:\PyCharm_project\pythonProject\models'
result_dir = r'D:\PyCharm_project\pythonProject\results'
os.makedirs(model_dir, exist_ok=True)
os.makedirs(result_dir, exist_ok=True)

# -------------------------- 6. Model Training and Evaluation (Core Fix: Model-specific sample_weight adaptation) --------------------------
for model_name, model in models.items():
    print(f"\n{'=' * 50}\nTraining and Evaluating: {model_name}")
    print(f"{'=' * 50}")

    # Tree models do not require standardization, KNN does
    X_train_use = X_train if model_name in ['ExtraTreesRegressor', 'RandomForestRegressor'] else X_train_scaled
    X_test_use = X_test if model_name in ['ExtraTreesRegressor', 'RandomForestRegressor'] else X_test_scaled

    # Grid search + 5-fold validation
    grid = GridSearchCV(
        estimator=model,
        param_grid=param_grids.get(model_name, {}),
        cv=kf,
        scoring='neg_mean_absolute_error',
        n_jobs=-1
    )

    # Core Fix: Adapt training parameters by model type
    # Tree models (ExtraTrees/RandomForest) support sample_weight (passed to optimize hypoxemia interval); KNN does not (train directly)
    if model_name in ['ExtraTreesRegressor', 'RandomForestRegressor']:
        grid.fit(X_train_use, y_train, sample_weight=sample_weights)
    else:
        grid.fit(X_train_use, y_train)  # KNN has no sample_weight parameter
    best_estimator = grid.best_estimator_

    # Print grid search results
    print(f"Best Hyperparameters: {grid.best_params_}")
    print(f"5-Fold CV Mean MAE: {-(grid.best_score_):.3f}")

    # -------------------------- New: Calculate Efficiency Metrics --------------------------
    # 1. Parameter count statistics
    params_k = count_model_params(best_estimator)
    # 2. Inference time statistics
    infer_time_ms = measure_inference_time(best_estimator, X_test_use)
    # Store efficiency metrics
    model_efficiency[model_name] = {
        'params_k': params_k,  # Parameter count (thousand nodes/thousand parameters)
        'infer_time_ms': infer_time_ms  # Single-sample inference time (ms)
    }
    # Print efficiency metrics
    print(f"\n--- Model Efficiency Metrics ---")
    print(f"Model Parameters (K): {params_k} K")
    print(f"Single Sample Inference Time: {infer_time_ms} ms")

    # -------------------------- Detailed 5-Fold Metrics (adapted for DataFrame/array) --------------------------
    print(f"\n--- 5-Fold CV Detailed Metrics (Each Fold + Statistics) ---")
    fold_metrics = {
        'overall': [],
        'Hypoxemia (70-90)': [],
        'Sub-normal (90-95)': [],
        'Normoxia (95-100)': []
    }
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_train_use), 1):
        # Compatible row slicing for DataFrame and Numpy array
        X_fold_train = X_train_use.iloc[train_idx, :] if isinstance(X_train_use, pd.DataFrame) else X_train_use[
            train_idx]
        X_fold_val = X_train_use.iloc[val_idx, :] if isinstance(X_train_use, pd.DataFrame) else X_train_use[val_idx]
        y_fold_train = y_train.iloc[train_idx]
        y_fold_val = y_train.iloc[val_idx]

        # Intra-fold training also adapted by model: tree models receive weights, KNN does not
        if model_name in ['ExtraTreesRegressor', 'RandomForestRegressor']:
            # Intra-fold sample weights (generated from current fold's training set labels)
            fold_train_labels = y_fold_train.apply(get_stratify_label)
            fold_sample_weights = np.where(fold_train_labels == 0, weights, 1)
            best_estimator.fit(X_fold_train, y_fold_train, sample_weight=fold_sample_weights)
        else:
            best_estimator.fit(X_fold_train, y_fold_train)

        # Validation set prediction and metric calculation
        y_fold_pred = best_estimator.predict(X_fold_val)
        fold_overall = evaluate_model(y_fold_val, y_fold_pred)
        fold_interval = evaluate_by_spo2_interval(y_fold_val, y_fold_pred)

        # Store metrics
        fold_metrics['overall'].append(fold_overall)
        for interval in fold_interval.keys():
            if isinstance(fold_interval[interval], dict):
                fold_metrics[interval].append(fold_interval[interval])

        # Print current fold detailed metrics
        print(f"\nFold {fold_idx} - Overall: {fold_overall}")
        for interval, metrics in fold_interval.items():
            print(f"Fold {fold_idx} - {interval}: {metrics}")

    # Calculate and print 5-fold metric statistics (mean ± standard deviation)
    print(f"\n--- 5-Fold CV Statistics (Mean ± Std) ---")
    for metric_type, metrics_list in fold_metrics.items():
        if len(metrics_list) == 0:
            continue
        mae_vals = [m['MAE'] for m in metrics_list]
        rmse_vals = [m['RMSE'] for m in metrics_list]
        r2_vals = [m['R2'] for m in metrics_list]
        pcc_vals = [m['PCC'] for m in metrics_list]
        # Calculate mean and standard deviation
        mae_mean, mae_std = round(np.mean(mae_vals), 3), round(np.std(mae_vals), 3)
        rmse_mean, rmse_std = round(np.mean(rmse_vals), 3), round(np.std(rmse_vals), 3)
        r2_mean, r2_std = round(np.mean(r2_vals), 3), round(np.std(r2_vals), 3)
        pcc_mean, pcc_std = round(np.mean(pcc_vals), 3), round(np.std(pcc_vals), 3)
        # Print statistical results
        print(f"{metric_type}:")
        print(f"  MAE: {mae_mean} ± {mae_std} | RMSE: {rmse_mean} ± {rmse_std}")
        print(f"  R2: {r2_mean} ± {r2_std} | PCC: {pcc_mean} ± {pcc_std}")
    # -------------------------- End of Detailed 5-Fold Metrics --------------------------

    # Full metric evaluation with 5-fold cross-validation
    cv_mae = -cross_val_score(
        best_estimator, X_train_use, y_train,
        cv=kf,
        scoring='neg_mean_absolute_error'
    ).mean()
    cv_rmse = -cross_val_score(
        best_estimator, X_train_use, y_train,
        cv=kf,
        scoring='neg_root_mean_squared_error'
    ).mean()
    cv_r2 = cross_val_score(
        best_estimator, X_train_use, y_train,
        cv=kf,
        scoring='r2'
    ).mean()
    print(f"\n5-Fold CV Summary - MAE: {cv_mae:.3f}, RMSE: {cv_rmse:.3f}, R2: {cv_r2:.3f}")

    # Test set prediction and evaluation (overall + 3 intervals)
    y_pred = best_estimator.predict(X_test_use)
    test_overall_metrics = evaluate_model(y_test, y_pred)
    test_interval_metrics = evaluate_by_spo2_interval(y_test, y_pred)

    # Print test set results
    print(f"\nTest Set Overall Metrics: {test_overall_metrics}")
    print("Test Set Metrics by SpO2 Interval (Your Original Stratification):")
    for interval, metrics in test_interval_metrics.items():
        print(f"  {interval}: {metrics}")

    # Store model results (including per-fold detailed metrics + efficiency metrics)
    all_model_results[model_name] = {
        'cv_fold_metrics': fold_metrics,
        'cv_metrics': {'MAE': round(cv_mae, 3), 'RMSE': round(cv_rmse, 3), 'R2': round(cv_r2, 3)},
        'test_overall': test_overall_metrics,
        'test_interval': test_interval_metrics,
        'best_estimator': best_estimator,
        'efficiency': model_efficiency[model_name]  # New: Add efficiency metrics
    }

    # Update optimal model (Modification 2: Select by test set RMSE (lower = better))
    if test_overall_metrics['RMSE'] < best_rmse:
        best_rmse = test_overall_metrics['RMSE']
        best_model = best_estimator
        best_model_name = model_name

# -------------------------- 7. Result Summary and Model Saving --------------------------
print(f"\n{'=' * 60}")
print(f"Best Model Selected: {best_model_name} (Test Set RMSE: {best_rmse:.3f})")  # Modification 3: Print optimal model's RMSE
print(f"{'=' * 60}")

# Print efficiency metric summary
print(f"\n--- Model Efficiency Summary ---")
for model_name, eff in model_efficiency.items():
    print(f"{model_name:22s} | Params: {eff['params_k']} K | Inference Time: {eff['infer_time_ms']} ms")

# Save models and results (with "optimized" identifier to distinguish from original models)
joblib.dump(best_model, os.path.join(model_dir, 'best_spo2_optimized_model.joblib'))
joblib.dump(scaler, os.path.join(model_dir, 'spo2_robust_scaler.joblib'))
joblib.dump(feature_names, os.path.join(model_dir, 'feature_names.joblib'))
joblib.dump(all_model_results, os.path.join(result_dir, 'all_optimized_model_results.joblib'))
# New: Save efficiency metrics
joblib.dump(model_efficiency, os.path.join(result_dir, 'model_efficiency_metrics.joblib'))

# Print performance summary table (retain MAE and show RMSE for comprehensiveness)
print("\n=== Model Performance Summary (Test Set RMSE/MAE) ===")
for model_name, res in all_model_results.items():
    hypoxemia_rmse = res['test_interval']['Hypoxemia (70-90)']['RMSE'] if isinstance(
        res['test_interval']['Hypoxemia (70-90)'], dict) else 'N/A'
    hypoxemia_mae = res['test_interval']['Hypoxemia (70-90)']['MAE'] if isinstance(
        res['test_interval']['Hypoxemia (70-90)'], dict) else 'N/A'
    print(f"{model_name:22s} | Overall RMSE: {res['test_overall']['RMSE']:.3f} | Hypoxemia (70-90) RMSE: {hypoxemia_rmse}")

print(f"\nAll files saved successfully to:\n  Model dir: {model_dir}\n  Result dir: {result_dir}")

# # Extract 5-fold validation set overall RMSE for each model (Modification 4: Replace with RMSE as core metric for significance testing)
# et_rmse = [m['RMSE'] for m in all_model_results['ExtraTreesRegressor']['cv_fold_metrics']['overall']]
# rf_rmse = [m['RMSE'] for m in all_model_results['RandomForestRegressor']['cv_fold_metrics']['overall']]
# knn_rmse = [m['RMSE'] for m in all_model_results['KNeighborsRegressor']['cv_fold_metrics']['overall']]
#
# # 1. Paired t-test (compare optimal model ExtraTrees with others, test performance difference significance based on RMSE)
# et_vs_rf_t, et_vs_rf_p = ttest_rel(et_rmse, rf_rmse)
# et_vs_knn_t, et_vs_knn_p = ttest_rel(et_rmse, knn_rmse)
#
# # 2. Wilcoxon signed-rank test (non-parametric test based on RMSE, more suitable for small samples/non-normal distributions, preferred by reviewers)
# et_vs_rf_w, et_vs_rf_pw = wilcoxon(et_rmse, rf_rmse)
# et_vs_knn_w, et_vs_knn_pw = wilcoxon(et_rmse, knn_rmse)
#
# # Print test results (Modification 5: Label test metric as RMSE, p<0.05 indicates statistically significant performance difference)
# print(f"\n=== Statistical Significance Testing (5-Fold CV RMSE, p<0.05 = Significant) ===")
# print(f"ExtraTrees vs RandomForest - t-test: t={et_vs_rf_t:.3f}, p-value={et_vs_rf_p:.4f} | Wilcoxon: stat={et_vs_rf_w:.3f}, p-value={et_vs_rf_pw:.4f}")
# print(f"ExtraTrees vs KNeighbors - t-test: t={et_vs_knn_t:.3f}, p-value={et_vs_knn_p:.4f} | Wilcoxon: stat={et_vs_knn_w:.3f}, p-value={et_vs_knn_pw:.4f}")