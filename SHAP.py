import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import joblib
import os
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr

# -------------------------- Global Configuration --------------------------
plt.rcParams['font.sans-serif'] = ['Times New Roman']  # Standard academic font, support subscript/special chars
plt.rcParams['axes.unicode_minus'] = False  # Fix negative sign display
plt.rcParams['figure.dpi'] = 300  # High resolution DPI
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['figure.figsize'] = (12, 8)  # Default figure size
import warnings
warnings.filterwarnings('ignore')  # Close all useless warnings

# File Paths
CSV_PATH = r'D:\PyCharm_project\pythonProject\sel_fea\selected_fea_finger_dataset.csv'
MODEL_DIR = r'D:\PyCharm_project\pythonProject\models'
RESULT_DIR = r'D:\PyCharm_project\pythonProject\results'
SHAP_DIR = r'D:\PyCharm_project\pythonProject\shap_results'
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(SHAP_DIR, exist_ok=True)

# Global Parameters
SEED = 42
TARGET_COL = 'SpO2'
# SpO2 Interval Definition
INTERVALS = {
    'Hypoxemia (70-90)': (70, 90),
    'Sub-normal (90-95)': (90, 95),
    'Normoxia (95-100)': (95, 100)
}


# -------------------------- 1. Core Function Definition --------------------------
def get_stratify_label(spo2):
    """SpO2 interval label function"""
    if spo2 <= 90:
        return 0  # Hypoxemia
    elif spo2 <= 95:
        return 1  # Sub-normal
    else:
        return 2  # Normoxia


def evaluate_model(y_true, y_pred):
    """Model evaluation function"""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    pcc, _ = pearsonr(y_true, y_pred)
    return {
        'MAE': round(mae, 3), 'RMSE': round(rmse, 3),
        'R2': round(r2, 3), 'PCC': round(pcc, 3)
    }


def split_by_spo2_interval(X, y, intervals):
    """Split data by SpO2 intervals"""
    interval_data = {}
    for name, (low, high) in intervals.items():
        mask = (y >= low) & (y <= high)
        if np.sum(mask) > 0:
            interval_data[name] = (X[mask], y[mask])
        else:
            interval_data[name] = (None, None)
    return interval_data


def select_typical_cases(X, y, y_pred, intervals, n_cases=1):
    """Select typical cases (1 case per interval, prioritize hypoxemia)"""
    cases = {}
    for name, (low, high) in intervals.items():
        mask = (y >= low) & (y <= high)
        if np.sum(mask) == 0:
            cases[name] = None
            continue
        # Calculate MAE in this interval
        mae = np.abs(y[mask] - y_pred[mask])
        # Hypoxemia: select cases with minimum MAE (successful prediction)
        if name == 'Hypoxemia (70-90)':
            case_idx = mae.argsort()[:n_cases]
        # Other intervals: select cases near median MAE (typical samples)
        else:
            mae_median = np.median(mae)
            mae_diff = np.abs(mae - mae_median)
            case_idx = mae_diff.argsort()[:n_cases]
        # Convert to original data index
        original_idx = y[mask].index[case_idx]
        cases[name] = original_idx
    return cases


# -------------------------- 2. Data Loading and Preprocessing --------------------------
print("=== Data Loading and Preprocessing ===")
# Load data (only 20 rows for fast test)
df = pd.read_csv(CSV_PATH)
# df = pd.read_csv(CSV_PATH, nrows=100)
df = df.dropna(axis=1, how="any")
# Filter by SQI
sqi_th = 0
if 'red_SQI' in df.columns and 'ir_SQI' in df.columns:
    df = df[(df['red_SQI'] >= sqi_th) & (df['ir_SQI'] >= sqi_th)]

# Auto identify features (all columns except SpO2)
feature_cols = [col for col in df.columns if col not in [TARGET_COL, 'red_SQI', 'ir_SQI']]
features = df[feature_cols]
target = df[TARGET_COL]
print(f"Auto-identified features: {len(feature_cols)}")
print(f"Feature names: {feature_cols}")
print(f"Data volume: {len(df)}")

# Stratified train-test split
stratify_labels = target.apply(get_stratify_label)
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=SEED,
    stratify=stratify_labels
)

# Standardization (RobustScaler, anti-outlier)
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# Convert to DataFrame (for SHAP feature name matching)
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=feature_cols, index=X_train.index)
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=feature_cols, index=X_test.index)

# -------------------------- 3. Model Definition and Training --------------------------
print("\n=== Model Training ===")
# Model configuration (optimized hyperparameters)
models = {
    'ExtraTreesRegressor': ExtraTreesRegressor(
        n_estimators=200, min_samples_split=4, min_samples_leaf=2,
        max_depth=30, random_state=SEED, n_jobs=-1
    )
}

# Cross-validation configuration
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
train_stratify_labels = y_train.apply(get_stratify_label)
sample_weights = np.where(train_stratify_labels == 0, 10, 1)

# Train models and select the best one (by test MAE)
best_model = None
best_mae = float('inf')
best_model_name = ""
all_model_results = {}

for model_name, model in models.items():
    print(f"\nTraining model: {model_name}")
    # Select training data (tree models no need scaling, KNN need)
    X_train_use = X_train if model_name in ['ExtraTreesRegressor', 'RandomForestRegressor'] else X_train_scaled_df
    X_test_use = X_test if model_name in ['ExtraTreesRegressor', 'RandomForestRegressor'] else X_test_scaled_df

    # Training (sample weight for tree models)
    if model_name in ['ExtraTreesRegressor', 'RandomForestRegressor']:
        model.fit(X_train_use, y_train, sample_weight=sample_weights)
    else:
        model.fit(X_train_use, y_train)

    # Test set evaluation
    y_pred = model.predict(X_test_use)
    test_metrics = evaluate_model(y_test, y_pred)
    print(f"Test set MAE: {test_metrics['MAE']}, R2: {test_metrics['R2']}")

    # Save results
    all_model_results[model_name] = {
        'model': model,
        'test_metrics': test_metrics,
        'y_pred': y_pred
    }

    # Update best model
    if test_metrics['MAE'] < best_mae:
        best_mae = test_metrics['MAE']
        best_model = model
        best_model_name = model_name
        best_X_test = X_test_use

print(f"\nBest model: {best_model_name}, Test set MAE: {best_mae}")
# Save best model and scaler
joblib.dump(best_model, os.path.join(MODEL_DIR, 'best_spo2_shap_model.joblib'))
joblib.dump(scaler, os.path.join(MODEL_DIR, 'spo2_robust_scaler_shap.joblib'))
joblib.dump(feature_cols, os.path.join(MODEL_DIR, 'feature_names_shap.joblib'))

# -------------------------- 4. SHAP Core Interpretability Analysis --------------------------
print("\n=== SHAP Interpretability Analysis Start ===")
# Best model prediction results
y_test_pred = best_model.predict(best_X_test)
# Prepare data for SHAP
X_shap = best_X_test.values if isinstance(best_X_test, pd.DataFrame) else best_X_test
y_shap = y_test.values
y_shap_pred = y_test_pred

# Initialize SHAP explainer (TreeExplainer for tree models, fast calculation)
if best_model_name in ['ExtraTreesRegressor', 'RandomForestRegressor']:
    explainer = shap.TreeExplainer(best_model)
else:
    explainer = shap.KernelExplainer(best_model.predict, shap.sample(X_shap, 100), feature_names=feature_cols,
                                     random_state=SEED)

# Calculate SHAP values
print("Calculating SHAP values...")
shap_values = explainer.shap_values(X_shap)

# Convert to SHAP Explanation object (for visualization)
shap_expl = shap.Explanation(
    values=shap_values,
    base_values=explainer.expected_value,
    data=X_shap,
    feature_names=feature_cols
)

# -------------------------- 4.1 Global Feature Importance --------------------------
print("Generating Global Feature Importance...")
# 1. SHAP Beeswarm Plot
plt.figure(figsize=(14, 8))
# Receive ax object for custom x-axis configuration
ax = shap.plots.beeswarm(shap_expl, show=False)
# Custom x-axis configuration (correct parameter name)
ax.set_xlabel('SHAP Value', fontsize=12, fontfamily='Times New Roman')  # X-axis label
ax.tick_params(axis='x', labelsize=10, labelfontfamily='Times New Roman')  # Correct: fontfamily → labelfontfamily
plt.tight_layout()
plt.savefig(os.path.join(SHAP_DIR, 'shap_global_beeswarm.png'), bbox_inches='tight')
plt.close()

# 2. SHAP Bar Plot (Top20 features)
plt.figure(figsize=(14, 8))
# Receive ax object for custom x-axis configuration
ax = shap.plots.bar(shap_expl, show=False)
# Custom x-axis configuration (correct parameter name)
ax.set_xlabel('Mean Absolute SHAP Value', fontsize=12, fontfamily='Times New Roman')  # X-axis label
ax.tick_params(axis='x', labelsize=10, labelfontfamily='Times New Roman')  # Correct: fontfamily → labelfontfamily
plt.tight_layout()
plt.savefig(os.path.join(SHAP_DIR, 'shap_global_bar.png'), bbox_inches='tight')
plt.close()

# Calculate and save global SHAP importance
global_shap_importance = pd.DataFrame({
    'Feature': feature_cols,
    'SHAP_Mean_Abs': np.abs(shap_values).mean(axis=0),
    'SHAP_Mean': shap_values.mean(axis=0)
})
global_shap_importance = global_shap_importance.sort_values('SHAP_Mean_Abs', ascending=False).reset_index(drop=True)
global_shap_importance.to_csv(os.path.join(SHAP_DIR, 'global_shap_feature_importance.csv'), index=False)
print("Global SHAP importance saved: global_shap_feature_importance.csv")
print("Top10 Core Features:")
print(global_shap_importance.head(10))

# -------------------------- 4.2 SpO2 Interval-wise Feature Importance --------------------------
print("\nGenerating SpO2 Interval-wise Feature Importance...")
# Split test set by SpO2 intervals
interval_data = split_by_spo2_interval(best_X_test, y_test, INTERVALS)
interval_shap_importance = {}

for interval_name, (X_int, y_int) in interval_data.items():
    if X_int is None:
        interval_shap_importance[interval_name] = None
        continue
    print(f"Analyzing interval: {interval_name}, Sample count: {len(X_int)}")
    # Get mask for current interval
    int_mask = y_test.isin(y_int)
    shap_vals_int = shap_values[int_mask]
    X_int_vals = X_shap[int_mask]

    # Calculate interval-wise SHAP importance
    int_importance = pd.DataFrame({
        'Feature': feature_cols,
        'SHAP_Mean_Abs': np.abs(shap_vals_int).mean(axis=0),
        'SHAP_Mean': shap_vals_int.mean(axis=0)
    })
    int_importance = int_importance.sort_values('SHAP_Mean_Abs', ascending=False).reset_index(drop=True)
    interval_shap_importance[interval_name] = int_importance
    # Save interval importance
    int_importance.to_csv(
        os.path.join(SHAP_DIR, f'shap_importance_{interval_name.replace(" ", "_").replace("(", "").replace(")", "")}.csv'),
        index=False
    )

    # Generate interval SHAP Beeswarm Plot
    shap_expl_int = shap.Explanation(
        values=shap_vals_int,
        base_values=explainer.expected_value,
        data=X_int_vals,
        feature_names=feature_cols
    )
    plt.figure(figsize=(14, 8))
    ax = shap.plots.beeswarm(shap_expl_int, show=False, max_display=15)
    ax.set_xlabel('SHAP Value', fontsize=12, fontfamily='Times New Roman')  # X-axis label
    plt.tight_layout()
    plt.savefig(
        os.path.join(SHAP_DIR, f'shap_{interval_name.replace(" ", "_").replace("(", "").replace(")", "")}_beeswarm.png'),
        bbox_inches='tight'
    )
    plt.close()

# Save interval importance summary to Excel
with pd.ExcelWriter(os.path.join(SHAP_DIR, 'interval_shap_feature_importance.xlsx'), engine='openpyxl') as writer:
    global_shap_importance.to_excel(writer, sheet_name='Global', index=False)
    for interval_name, int_importance in interval_shap_importance.items():
        if int_importance is not None:
            sheet_name = interval_name[:15]  # Excel sheet name length limit
            int_importance.to_excel(writer, sheet_name=sheet_name, index=False)
print("Interval-wise SHAP importance saved to Excel: interval_shap_feature_importance.xlsx")

# -------------------------- 4.3 Typical Case Local SHAP Explanation --------------------------
print("\nGenerating Typical Case Local SHAP Explanation...")
# Select typical cases (1 per interval)
typical_cases = select_typical_cases(best_X_test, y_test, y_test_pred, INTERVALS, n_cases=1)
case_analysis = []

for interval_name, case_idx in typical_cases.items():
    if case_idx is None:
        continue
    for idx in case_idx:
        # Find case position in SHAP data
        case_pos = np.where(best_X_test.index == idx)[0][0]
        # Case basic info
        case_info = {
            'Interval': interval_name,
            'Sample_Index': idx,
            'SpO2_True': round(y_test.loc[idx], 2),
            'SpO2_Pred': round(y_test_pred[case_pos], 2),
            'MAE': round(np.abs(y_test.loc[idx] - y_test_pred[case_pos]), 3)
        }
        case_analysis.append(case_info)
        print(f"\nTypical Case - {interval_name}:")
        print(f"Sample Index: {idx}, True Value: {case_info['SpO2_True']}, Predicted Value: {case_info['SpO2_Pred']}, MAE: {case_info['MAE']}")

        # 1. SHAP Force Plot (core local explanation)
        plt.figure(figsize=(16, 10))
        shap.plots.force(
            explainer.expected_value,
            shap_values[case_pos],
            best_X_test.iloc[case_pos] if isinstance(best_X_test, pd.DataFrame) else best_X_test[case_pos],
            feature_names=feature_cols,
            show=False,
            matplotlib=True,
            text_rotation=0
        )
        plt.title(
            f'True: {case_info["SpO2_True"]} | Predicted: {case_info["SpO2_Pred"]} | MAE: {case_info["MAE"]}',
            fontsize=14, pad=20)
        plt.tight_layout()
        plt.savefig(
            os.path.join(SHAP_DIR, f'shap_force_{interval_name.replace(" ", "_").replace("(", "").replace(")", "")}_case_{idx}.png'),
            bbox_inches='tight'
        )
        plt.close()

        # 2. SHAP Decision Plot
        plt.figure(figsize=(16, 10))
        shap.plots.decision(
            explainer.expected_value,
            shap_values[case_pos],
            feature_names=feature_cols,
            show=False
        )
        plt.title(
            f'True: {case_info["SpO2_True"]} | Predicted: {case_info["SpO2_Pred"]}',
            fontsize=14, pad=20)
        plt.tight_layout()
        plt.savefig(
            os.path.join(SHAP_DIR, f'shap_decision_{interval_name.replace(" ", "_").replace("(", "").replace(")", "")}_case_{idx}.png'),
            bbox_inches='tight'
        )
        plt.close()

        # Save single sample SHAP values
        case_shap = pd.DataFrame({
            'Feature': feature_cols,
            'Feature_Value': best_X_test.iloc[case_pos].values if isinstance(best_X_test, pd.DataFrame) else best_X_test[case_pos],
            'SHAP_Value': shap_values[case_pos],
            'SHAP_Abs_Value': np.abs(shap_values[case_pos])
        })
        case_shap = case_shap.sort_values('SHAP_Abs_Value', ascending=False).reset_index(drop=True)
        case_shap.to_csv(
            os.path.join(SHAP_DIR, f'shap_values_{interval_name.replace(" ", "_").replace("(", "").replace(")", "")}_case_{idx}.csv'),
            index=False
        )

# Save case analysis summary
case_analysis_df = pd.DataFrame(case_analysis)
case_analysis_df.to_csv(os.path.join(SHAP_DIR, 'typical_cases_analysis.csv'), index=False)
print("\nTypical case analysis saved: typical_cases_analysis.csv")

# -------------------------- 5. Result Summary and Saving --------------------------
print("\n=== SHAP Interpretability Analysis Completed ===")
print(f"All SHAP results saved to: {SHAP_DIR}")
print(f"Generated files include:")
print("  1. Global Feature Importance: Beeswarm plot, Bar plot, CSV score table")
print("  2. Interval-wise Feature Importance: Per-interval beeswarm plots, Excel summary, per-interval CSV")
print("  3. Typical Case Analysis: SHAP force plots, decision plots, single sample SHAP values, case summary table")
print(f"\nBest model saved to: {os.path.join(MODEL_DIR, 'best_spo2_shap_model.joblib')}")
print(f"Feature names saved to: {os.path.join(MODEL_DIR, 'feature_names_shap.joblib')}")

# Save core SHAP data for further analysis
shap_core_data = {
    'shap_values': shap_values,
    'base_value': explainer.expected_value,
    'X_test': best_X_test,
    'y_test': y_test,
    'y_test_pred': y_test_pred,
    'feature_names': feature_cols,
    'global_importance': global_shap_importance,
    'interval_importance': interval_shap_importance,
    'typical_cases': typical_cases
}
joblib.dump(shap_core_data, os.path.join(SHAP_DIR, 'shap_core_data.joblib'))
print(f"Core SHAP data saved: shap_core_data.joblib (includes SHAP values, feature importance, etc.)")

# Final core conclusion
top5_feat = global_shap_importance['Feature'].head(5).tolist()
print(f"\nCore Conclusion: The Top5 core features for SpO2 prediction by {best_model_name} are: {', '.join(top5_feat)}")
print("All feature importance is quantified based on SHAP values, which is based on game theory and has statistical rigor.")