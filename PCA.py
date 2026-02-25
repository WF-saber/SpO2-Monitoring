#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PCA Feature Selection Tool
Open Source License: MIT
Purpose: Select top-k features using PCA component weights, calculate variance contribution,
         save results to file, and visualize feature importance.
"""

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib

# Configure matplotlib for consistent visualization
matplotlib.use('TkAgg')
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'Arial'


def pca_feature_selection(output_prefix: str, X_train: np.ndarray, features_df: pd.DataFrame, top_k: int) -> None:
    """
    Core PCA feature selection implementation (stripped of unused parameters/imports).

    Parameters:
        output_prefix (str): Prefix for output file (e.g., "experiment1" → "PCA_fea_experiment1.txt")
        X_train (np.ndarray): Preprocessed (scaled/imputed) training feature matrix (shape: [n_samples, n_features])
        features_df (pd.DataFrame): Original feature DataFrame (only used for column names)
        top_k (int): Number of top features to select (must be ≤ number of features)

    Raises:
        ValueError: If top_k is invalid (≤0 or > number of features)
        TypeError: If inputs are not of expected type
    """
    # Input validation (critical for open-source robustness)
    if not isinstance(X_train, np.ndarray):
        raise TypeError("X_train must be a numpy array (preprocessed/scaled)")
    if not isinstance(features_df, pd.DataFrame):
        raise TypeError("features_df must be a pandas DataFrame (for feature names)")
    if top_k <= 0 or top_k > X_train.shape[1]:
        raise ValueError(f"top_k must be between 1 and {X_train.shape[1]} (number of features)")

    # Step 1: Fit PCA on training data
    print("\n=== PCA Feature Selection ===")
    pca = PCA(n_components=top_k)
    pca.fit(X_train)  # Only fit (no transform needed for feature selection)

    # Step 2: Calculate variance explained
    total_variance = sum(pca.explained_variance_ratio_)
    print(f"Total variance explained by top-{top_k} components: {total_variance:.3f} ({total_variance * 100:.1f}%)")

    # Step 3: Compute feature importance (sum of absolute component weights)
    feature_importance = {}
    for idx, feat_name in enumerate(features_df.columns):
        feature_importance[feat_name] = np.abs(pca.components_[:, idx]).sum()

    # Step 4: Sort features by importance and save top-k
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    top_features = [feat for feat, _ in sorted_features[:top_k]]

    # Save results to text file (open-source standard output)
    with open(f"PCA_selected_features_{output_prefix}.txt", "w") as f:
        f.write(f"Top {top_k} Features (PCA Importance)\n")
        f.write(f"Total Variance Explained: {total_variance:.3f}\n")
        f.write("-" * 50 + "\n")
        for rank, (feat, imp) in enumerate(sorted_features[:top_k], 1):
            f.write(f"{rank}. {feat} (Importance: {imp:.3f})\n")

    # Step 5: Print results to console
    print(f"\nTop {top_k} Selected Features:")
    for rank, (feat, imp) in enumerate(sorted_features[:top_k], 1):
        # Calculate variance-weighted contribution (more meaningful than raw importance)
        variance_contrib = sum(
            pca.explained_variance_ratio_[i] * np.abs(pca.components_[i, features_df.columns.get_loc(feat)])
            for i in range(top_k))
        print(f"{rank:2d}. {feat:<20} | Raw Importance: {imp:.3f} | Variance Contribution: {variance_contrib:.3f}")

    # Step 6: Visualize top-k feature importance
    plt.figure(figsize=(10, 6))
    feat_names = [feat for feat, _ in sorted_features[:top_k]]
    feat_values = [imp for _, imp in sorted_features[:top_k]]

    plt.barh(range(len(feat_names)), feat_values, color="#2E86AB")
    plt.yticks(range(len(feat_names)), feat_names)
    plt.xlabel("Feature Importance (Sum of Absolute PCA Weights)")
    plt.ylabel("Feature Name")
    plt.title(f"Top {top_k} Features - PCA Importance")
    plt.gca().invert_yaxis()  # Show highest importance at top
    plt.tight_layout()  # Prevent label cutoff
    plt.show()


# ------------------------------
# Minimal Example Usage (for open-source documentation)
# ------------------------------
if __name__ == "__main__":
    # Example: Create dummy data to demonstrate usage
    n_samples = 1000
    n_features = 10
    X = np.random.randn(n_samples, n_features)  # Simulated scaled features
    feature_names = [f"Feature_{i + 1}" for i in range(n_features)]
    features_df = pd.DataFrame(X, columns=feature_names)

    # Run PCA feature selection (select top 5 features)
    try:
        pca_feature_selection(
            output_prefix="demo",
            X_train=X,
            features_df=features_df,
            top_k=5
        )
    except (ValueError, TypeError) as e:
        print(f"Error: {e}")