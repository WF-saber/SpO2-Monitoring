# ==============================================
# Complete Standalone Version: SpO2 3-Class Classification Evaluation
# Features: Data Loading → Preprocessing → Model Training → Classification Metrics → Visualization
# ==============================================
import pandas as pd
import numpy as np
import os
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.preprocessing import RobustScaler, label_binarize
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve, average_precision_score
)
from scipy.stats import pearsonr
import joblib

# -------------------------- GLOBAL CONFIGURATION (EASY CONTROL) --------------------------
# Path configuration
DATA_PATH = r'D:\PyCharm_project\pythonProject\sel_fea\selected_fea_finger_dataset.csv'
MODEL_DIR = r'D:\PyCharm_project\pythonProject\models'
RESULT_DIR = r'D:\PyCharm_project\pythonProject\results'

# Global font control (ONE PLACE TO ADJUST ALL SIZES)
GLOBAL_FONT_SIZE = {
    'title': 14,  # Title font size
    'label': 12,  # Axis label font size
    'legend': 16,  # Legend font size
    'annotation': 14,  # Annotation/text font size
    'tick': 12  # Axis tick font size
}

# Other configuration
RANDOM_STATE = 42
SQI_THRESHOLD = 0

# -------------------------- FONT SETUP (TIMES NEW ROMAN) --------------------------
warnings.filterwarnings('ignore')
# Set Times New Roman font for all plots (compatible with Windows)
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False  # Fix minus sign display
plt.rcParams['font.size'] = GLOBAL_FONT_SIZE['annotation']  # Base font size


# -------------------------- CORE FUNCTION DEFINITIONS --------------------------
def get_stratify_label(spo2):
    """Assign classification labels based on SpO2 ranges"""
    if spo2 <= 90:
        return 0  # Hypoxemia (70-90%)
    elif spo2 <= 95:
        return 1  # Sub-normal (90-95%)
    else:
        return 2  # Normoxia (95-100%)


def evaluate_model(y_true, y_pred):
    """Calculate regression metrics"""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    pcc, _ = pearsonr(y_true, y_pred)
    return {
        'MAE': round(mae, 3), 'RMSE': round(rmse, 3),
        'R2': round(r2, 3), 'PCC': round(pcc, 3)
    }


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """Plot and save confusion matrix (normalized)"""
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, ax2 = plt.subplots(1, 1, figsize=(8, 6))

    # Normalized confusion matrix
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', ax=ax2,
                xticklabels=class_names, yticklabels=class_names)
    ax2.set_xlabel('Monitored Class', fontsize=GLOBAL_FONT_SIZE['label'])
    ax2.set_ylabel('True Class', fontsize=GLOBAL_FONT_SIZE['label'])
    ax2.tick_params(axis='both', labelsize=GLOBAL_FONT_SIZE['tick'])

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Confusion matrix saved to: {save_path}")


def plot_multiclass_roc(y_true, y_pred_reg, class_labels, class_names, save_path):
    """Plot multiclass ROC curves (One-vs-Rest)"""
    y_true_bin = label_binarize(y_true, classes=class_labels)
    n_classes = y_true_bin.shape[1]

    # Convert regression predictions to classification probabilities
    center_0 = 80  # Hypoxemia center
    center_1 = 92.5  # Sub-normal center
    center_2 = 97.5  # Normoxia center
    dist_0 = np.abs(y_pred_reg - center_0)
    dist_1 = np.abs(y_pred_reg - center_1)
    dist_2 = np.abs(y_pred_reg - center_2)
    total_dist = dist_0 + dist_1 + dist_2
    y_pred_score = np.vstack([
        (1 - dist_0 / total_dist),
        (1 - dist_1 / total_dist),
        (1 - dist_2 / total_dist)
    ]).T

    # Calculate ROC curves and AUC scores
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Plot ROC curves
    plt.figure(figsize=(10, 8))
    colors = ['red', 'orange', 'green']
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label=f'{class_names[i]} (AUC = {roc_auc[i]:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)', fontsize=GLOBAL_FONT_SIZE['label'])
    plt.ylabel('True Positive Rate (TPR)', fontsize=GLOBAL_FONT_SIZE['label'])
    plt.legend(loc="lower right", fontsize=GLOBAL_FONT_SIZE['legend'])
    plt.grid(alpha=0.3)
    plt.tick_params(axis='both', labelsize=GLOBAL_FONT_SIZE['tick'])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ ROC curves saved to: {save_path}")
    return roc_auc


def plot_multiclass_pr(y_true, y_pred_reg, class_labels, class_names, save_path):
    """Plot multiclass Precision-Recall curves (One-vs-Rest)"""
    y_true_bin = label_binarize(y_true, classes=class_labels)
    n_classes = y_true_bin.shape[1]

    # Convert regression predictions to classification probabilities
    center_0 = 80  # Hypoxemia center
    center_1 = 92.5  # Sub-normal center
    center_2 = 97.5  # Normoxia center
    dist_0 = np.abs(y_pred_reg - center_0)
    dist_1 = np.abs(y_pred_reg - center_1)
    dist_2 = np.abs(y_pred_reg - center_2)
    total_dist = dist_0 + dist_1 + dist_2
    y_pred_score = np.vstack([
        (1 - dist_0 / total_dist),
        (1 - dist_1 / total_dist),
        (1 - dist_2 / total_dist)
    ]).T

    # Calculate PR curves and AP scores
    precision = dict()
    recall = dict()
    average_precision = dict()
    for i in range(n_classes):
        precision[i], recall[i], _ = precision_recall_curve(y_true_bin[:, i], y_pred_score[:, i])
        average_precision[i] = average_precision_score(y_true_bin[:, i], y_pred_score[:, i])

    # Plot PR curves
    plt.figure(figsize=(10, 8))
    colors = ['red', 'orange', 'green']
    for i, color in zip(range(n_classes), colors):
        plt.plot(recall[i], precision[i], color=color, lw=2,
                 label=f'{class_names[i]} (AP = {average_precision[i]:.3f})')

    plt.xlabel('Recall', fontsize=GLOBAL_FONT_SIZE['label'])
    plt.ylabel('Precision', fontsize=GLOBAL_FONT_SIZE['label'])
    plt.legend(loc="lower left", fontsize=GLOBAL_FONT_SIZE['legend'])
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.grid(alpha=0.3)
    plt.tick_params(axis='both', labelsize=GLOBAL_FONT_SIZE['tick'])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ PR curves saved to: {save_path}")
    return average_precision


def error_analysis(y_true_reg, y_pred_reg, y_true_class, y_pred_class, class_names, save_path):
    """Error analysis: identify challenging cases and generate statistical report"""
    error_df = pd.DataFrame({
        'True_SpO2': y_true_reg.values,
        'Predicted_SpO2': y_pred_reg,
        'True_Class': [class_names[i] for i in y_true_class.values],
        'Predicted_Class': [class_names[i] for i in y_pred_class.values],
        'Absolute_Error': np.abs(y_true_reg.values - y_pred_reg),
        'Correct_Classification': y_true_class.values == y_pred_class.values
    })

    # Statistical analysis by class
    error_stats = error_df.groupby('True_Class').agg({
        'Absolute_Error': ['mean', 'max', 'std'],
        'Correct_Classification': 'mean'
    }).round(3)

    # Identify challenging cases (misclassified + absolute error > 2)
    hard_cases = error_df[(~error_df['Correct_Classification']) & (error_df['Absolute_Error'] > 2)]
    hard_cases_stats = hard_cases['True_Class'].value_counts()

    # Save error analysis report
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("=== SpO2 Classification Error Analysis Report ===\n\n")
        f.write("1. Error Statistics by Class (Regression):\n")
        f.write(error_stats.to_string())
        f.write("\n\n2. Challenging Cases (Misclassification + Absolute Error > 2):\n")
        f.write(hard_cases_stats.to_string())
        f.write("\n\n3. Top 32 Challenging Cases Details:\n")
        f.write(hard_cases.head(32).to_string())

    # Plot error distribution
    plt.figure(figsize=(12, 6))
    for i, cls in enumerate(class_names):
        cls_error = error_df[error_df['True_Class'] == cls]['Absolute_Error']
        sns.histplot(cls_error, label=cls, alpha=0.5, bins=20, kde=True)

    plt.xlabel('Absolute Error (%)', fontsize=GLOBAL_FONT_SIZE['label'])
    plt.ylabel('Number of Samples', fontsize=GLOBAL_FONT_SIZE['label'])
    plt.legend(fontsize=GLOBAL_FONT_SIZE['legend'])
    plt.grid(alpha=0.3)
    plt.tick_params(axis='both', labelsize=GLOBAL_FONT_SIZE['tick'])
    plt.savefig(save_path.replace('.txt', '_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ Error analysis report saved to: {save_path}")
    print(f"✅ Error distribution plot saved to: {save_path.replace('.txt', '_distribution.png')}")
    return error_df, error_stats


def plot_feature_importance_heatmap(model, feature_names, save_path):
    """Plot feature importance heatmap (Top 32 features)"""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    top_features = [feature_names[i] for i in indices[:32]]  # Top 32 important features
    top_importances = importances[indices[:32]]

    plt.figure(figsize=(20, 8))
    sns.heatmap([top_importances], annot=True, fmt='.2f', cmap='YlOrRd',
                xticklabels=top_features, yticklabels=['Feature Importance'])
    plt.xticks(rotation=45, ha='right', fontsize=GLOBAL_FONT_SIZE['tick'])
    plt.yticks(fontsize=GLOBAL_FONT_SIZE['tick'])
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Feature importance heatmap saved to: {save_path}")


# -------------------------- MAIN EXECUTION --------------------------
if __name__ == '__main__':
    # Create directories if they don't exist
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    # Step 1: Data Loading and Preprocessing
    print("\n===== 1. Data Loading and Preprocessing =====")
    df = pd.read_csv(DATA_PATH)
    print(f"Original data shape: {df.shape}")

    # Data cleaning
    df = df.dropna(axis=1, how="any")
    df = df[(df['red_SQI'] >= SQI_THRESHOLD) & (df['ir_SQI'] >= SQI_THRESHOLD)]
    print(f"Preprocessed data shape: {df.shape}")

    # Balance sample distribution across classes
    low_df = df[df['SpO2'] <= 90]
    mid_low_df = df[(df['SpO2'] > 90) & (df['SpO2'] <= 95)]
    high_df = df[df['SpO2'] > 95]
    num_low = min(len(low_df), len(mid_low_df), len(high_df))

    low_df = low_df.sample(n=num_low, random_state=RANDOM_STATE)
    mid_low_df = mid_low_df.sample(n=num_low, random_state=RANDOM_STATE)
    high_df = high_df.sample(n=num_low, random_state=RANDOM_STATE)
    all_df = df
    print(f"Balanced data shape: {all_df.shape}")

    # Feature-target split
    features = all_df.drop(['SpO2', 'red_SQI', 'ir_SQI'], axis=1)
    target = all_df['SpO2']
    feature_names = features.columns.tolist()

    # Stratified train-test split
    stratify_labels = target.apply(get_stratify_label)
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=RANDOM_STATE,
        stratify=stratify_labels
    )

    # Feature scaling with RobustScaler
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Step 2: Model Training
    print("\n===== 2. Model Training =====")
    model = ExtraTreesRegressor(
        n_estimators=200,
        min_samples_split=4,
        min_samples_leaf=2,
        max_depth=30,
        n_jobs=-1
    )

    # Cross-validation setup
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        estimator=model,
        param_grid={},
        cv=kf,
        scoring='neg_mean_absolute_error',
        n_jobs=-1
    )

    # Sample weighting (higher weight for hypoxemia class)
    train_stratify_labels = y_train.apply(get_stratify_label)
    sample_weights = np.where(train_stratify_labels == 0, 10, 1)

    # Train model
    grid.fit(X_train, y_train, sample_weight=sample_weights)
    best_model = grid.best_estimator_
    print(f"Model training completed. Best parameters: {grid.best_params_}")

    # Step 3: Model Prediction
    print("\n===== 3. Model Prediction =====")
    y_pred_reg = best_model.predict(X_test)
    test_metrics = evaluate_model(y_test, y_pred_reg)
    print(f"Regression test metrics: {test_metrics}")

    # Step 4: Regression to Classification Conversion
    print("\n===== 4. Regression to Classification Evaluation =====")
    y_test_class = y_test.apply(get_stratify_label)
    y_pred_class = pd.Series(y_pred_reg).apply(get_stratify_label)
    class_names = ['Hypoxemia', 'Sub-normal', 'Normoxia']
    class_labels = [0, 1, 2]

    # Step 5: Classification Metrics Visualization
    # 5.1 Confusion Matrix
    cm_path = os.path.join(RESULT_DIR, 'spo2_confusion_matrix.png')
    plot_confusion_matrix(y_test_class, y_pred_class, class_names, cm_path)

    # 5.2 Classification Report
    print("\n=== Detailed Classification Report ===")
    print(classification_report(y_test_class, y_pred_class, target_names=class_names))

    # 5.3 ROC Curves
    roc_path = os.path.join(RESULT_DIR, 'spo2_roc_curve.png')
    roc_auc = plot_multiclass_roc(y_test_class, y_pred_reg, class_labels, class_names, roc_path)

    # 5.4 PR Curves
    pr_path = os.path.join(RESULT_DIR, 'spo2_pr_curve.png')
    ap_scores = plot_multiclass_pr(y_test_class, y_pred_reg, class_labels, class_names, pr_path)

    # 5.5 Error Analysis
    error_path = os.path.join(RESULT_DIR, 'spo2_error_analysis.txt')
    error_df, error_stats = error_analysis(y_test, y_pred_reg, y_test_class, y_pred_class, class_names, error_path)

    # 5.6 Feature Importance Heatmap
    heatmap_path = os.path.join(RESULT_DIR, 'spo2_feature_importance_heatmap.png')
    plot_feature_importance_heatmap(best_model, feature_names, heatmap_path)

    # Step 6: Save Models and Results
    print("\n===== 5. Save Models and Results =====")
    # Save trained model and scaler
    joblib.dump(best_model, os.path.join(MODEL_DIR, 'best_spo2_optimized_model.joblib'))
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'spo2_robust_scaler.joblib'))
    joblib.dump(feature_names, os.path.join(MODEL_DIR, 'feature_names.joblib'))

    # Save classification metrics summary
    classification_summary = {
        'roc_auc': roc_auc,
        'ap_scores': ap_scores,
        'class_accuracy': error_df.groupby('True_Class')['Correct_Classification'].mean().to_dict()
    }
    joblib.dump(classification_summary, os.path.join(RESULT_DIR, 'classification_metrics.joblib'))

    # Step 7: Final Summary
    print("\n===== 6. Classification Metrics Summary =====")
    print("1. ROC Curve AUC Scores:")
    for i, cls in enumerate(class_names):
        print(f"   - {cls}: {roc_auc[i]:.3f}")
    print("2. PR Curve AP Scores:")
    for i, cls in enumerate(class_names):
        print(f"   - {cls}: {ap_scores[i]:.3f}")
    print("3. Per-Class Classification Accuracy:")
    for cls in class_names:
        acc = error_df[error_df['True_Class'] == cls]['Correct_Classification'].mean()
        print(f"   - {cls}: {acc:.3f}")

    print("\n🎉 All analysis completed! Results saved to:", RESULT_DIR)