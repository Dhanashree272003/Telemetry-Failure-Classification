import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Directories and paths
BASE_DIR = r"c:\Users\ASUS\.gemini\antigravity-ide\scratch\telemetry_analysis"
ARTIFACT_DIR = r"C:\Users\ASUS\.gemini\antigravity-ide\brain\efee4357-bf00-47a5-9d00-f7cd1ebff4b8"
TRAIN_PATH = os.path.join(BASE_DIR, "train_featured.csv")
TEST_PATH = os.path.join(BASE_DIR, "test_featured.csv")

def main():
    print("Step 1: Loading train and test datasets...")
    if not os.path.exists(TRAIN_PATH) or not os.path.exists(TEST_PATH):
        raise FileNotFoundError("Feature CSV files not found. Run process_telemetry.py first.")
    
    df_train = pd.read_csv(TRAIN_PATH)
    df_test = pd.read_csv(TEST_PATH)
    
    print(f"Loaded train shape: {df_train.shape}")
    print(f"Loaded test shape: {df_test.shape}")
    
    # 7 Log Parameters
    log_cols = [
        'log_count', 'log_max_severity', 'log_critical_count', 'log_has_exception', 
        'log_has_novel_template', 'template_id', 'template_cluster_size'
    ]
    # 15 Engineering Metrics
    metric_cols = [
        'cache_miss', 'cpu', 'db_p99', 'disk_read', 'err', 'gc_p99', 
        'heap', 'http5xx', 'iops', 'p99', 'queue_lag', 'retry_cnt', 
        'rps', 'thread_pool', 'upstream_timeout'
    ]
    
    feature_cols = log_cols + metric_cols
    target_col = 'failure_mode'
    
    print(f"Features list ({len(feature_cols)}): {feature_cols}")
    print(f"Target column: {target_col}")
    
    X_train = df_train[feature_cols].copy()
    y_train = df_train[target_col].copy()
    X_test = df_test[feature_cols].copy()
    y_test = df_test[target_col].copy()
    
    # Fill missing values if any
    X_train = X_train.fillna(0.0)
    X_test = X_test.fillna(0.0)
    
    print("\nStep 2: Standardizing features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=feature_cols)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=feature_cols)
    
    # Get unique classes
    classes = sorted(y_train.unique())
    print(f"Unique failure modes ({len(classes)}): {classes}")
    
    print("\nStep 3: Training Logistic Regression model (per-class coefficients)...")
    lr_model = LogisticRegression(max_iter=2000, multi_class='multinomial', random_state=42)
    lr_model.fit(X_train_scaled, y_train)
    lr_y_pred = lr_model.predict(X_test_scaled)
    lr_acc = accuracy_score(y_test, lr_y_pred)
    print(f"Logistic Regression Accuracy: {lr_acc:.4f}")
    
    print("\nStep 4: Training Random Forest model (overall classification)...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train) # Random Forest doesn't strictly require scaling, train on raw features
    rf_y_pred = rf_model.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_y_pred)
    print(f"Random Forest Accuracy: {rf_acc:.4f}")
    
    print("\nRandom Forest Classification Report:")
    print(classification_report(y_test, rf_y_pred))
    
    # Create output directories if needed
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    
    print("\nStep 5: Generating Plot 1: Telemetry Signatures (Data Heatmap)...")
    # Group scaled train features by failure mode and compute mean
    X_train_scaled_df['failure_mode'] = y_train.values
    grouped_df = X_train_scaled_df.groupby('failure_mode').mean()
    
    # Reorder failure modes to keep NONE at the top or bottom for better aesthetics
    reordered_classes = [c for c in classes if c != 'NONE'] + ['NONE']
    grouped_df = grouped_df.reindex(reordered_classes)
    
    plt.figure(figsize=(15, 8))
    sns.set_theme(style="white")
    
    # Plot heatmap
    ax = sns.heatmap(
        grouped_df, 
        cmap="coolwarm", 
        center=0.0, 
        annot=True, 
        fmt=".2f", 
        linewidths=.5, 
        cbar_kws={'label': 'Mean Standardized Value (z-score)'}
    )
    plt.title("Telemetry Feature Signatures by Failure Mode (Mean Standardized Features)", fontsize=16, fontweight='bold', pad=20)
    plt.xlabel("Engineering Features + Log Parameters", fontsize=12, labelpad=10)
    plt.ylabel("Failure Modes (Target)", fontsize=12, labelpad=10)
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()
    
    # Save to both paths
    path_sig_base = os.path.join(BASE_DIR, "telemetry_signatures.png")
    path_sig_art = os.path.join(ARTIFACT_DIR, "telemetry_signatures.png")
    plt.savefig(path_sig_base, dpi=150)
    plt.savefig(path_sig_art, dpi=150)
    plt.close()
    print(f"Saved Telemetry Signatures Heatmap to:\n - {path_sig_base}\n - {path_sig_art}")
    
    print("\nStep 6: Generating Plot 2: Logistic Regression Coefficients Heatmap...")
    # Extract coefficients
    coef_matrix = lr_model.coef_ # Shape (n_classes, n_features)
    lr_classes = lr_model.classes_
    coef_df = pd.DataFrame(coef_matrix, columns=feature_cols, index=lr_classes)
    coef_df = coef_df.reindex(reordered_classes)
    
    plt.figure(figsize=(15, 8))
    ax = sns.heatmap(
        coef_df, 
        cmap="RdBu_r", 
        center=0.0, 
        annot=True, 
        fmt=".2f", 
        linewidths=.5, 
        cbar_kws={'label': 'Coefficient Weight'}
    )
    plt.title("Logistic Regression Coefficients by Failure Mode", fontsize=16, fontweight='bold', pad=20)
    plt.xlabel("Engineering Features + Log Parameters", fontsize=12, labelpad=10)
    plt.ylabel("Failure Modes (Target)", fontsize=12, labelpad=10)
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()
    
    path_coef_base = os.path.join(BASE_DIR, "model_coefficients.png")
    path_coef_art = os.path.join(ARTIFACT_DIR, "model_coefficients.png")
    plt.savefig(path_coef_base, dpi=150)
    plt.savefig(path_coef_art, dpi=150)
    plt.close()
    print(f"Saved Model Coefficients Heatmap to:\n - {path_coef_base}\n - {path_coef_art}")
    
    print("\nStep 7: Generating Plot 3: Confusion Matrix...")
    cm = confusion_matrix(y_test, rf_y_pred, labels=reordered_classes)
    cm_df = pd.DataFrame(cm, index=reordered_classes, columns=reordered_classes)
    
    plt.figure(figsize=(12, 10))
    ax = sns.heatmap(
        cm_df, 
        cmap="Blues", 
        annot=True, 
        fmt="d", 
        linewidths=.5, 
        cbar_kws={'label': 'Count'}
    )
    plt.title("Random Forest Classification Confusion Matrix", fontsize=16, fontweight='bold', pad=20)
    plt.xlabel("Predicted Failure Mode", fontsize=12, labelpad=10)
    plt.ylabel("Actual Failure Mode", fontsize=12, labelpad=10)
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()
    
    path_cm_base = os.path.join(BASE_DIR, "confusion_matrix.png")
    path_cm_art = os.path.join(ARTIFACT_DIR, "confusion_matrix.png")
    plt.savefig(path_cm_base, dpi=150)
    plt.savefig(path_cm_art, dpi=150)
    plt.close()
    print(f"Saved Confusion Matrix to:\n - {path_cm_base}\n - {path_cm_art}")
    
    print("\nClassification algorithm and visualizations completed successfully!")

if __name__ == "__main__":
    main()
