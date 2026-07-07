# Telemetry Failure Classification 📊🛡️

An end-to-end Machine Learning pipeline for telemetry log analytics, feature extraction, and failure mode classification. 

The pipeline ingests raw telemetry log entries, extracts key numerical parameters and log templates, trains classification models (Random Forest and Logistic Regression), and generates high-fidelity visualizations mapping system features to specific failure signatures.

---

## 🚀 Features

- **Stratified Train/Test Partitioning**: 80-20 split preserving failure mode distributions.
- **Drain3 Log Parser Integration**: Learns log templates on-the-fly and extracts log characteristics.
- **22-Dimensional Feature Engineering**:
  - **7 Log Parameters**: log counts, maximum severity, critical count, presence of exceptions, novel templates, template IDs, and cluster sizes.
  - **15 Metric Columns**: Regex-extracted metrics including `cpu`, `heap`, `p99`, `err`, `http5xx`, `db_p99`, `gc_p99`, etc.
- **Multi-Class Failure Classification**: High-accuracy prediction of 13 system states/failure modes (e.g., `MEMORY_LEAK`, `CPU_SATURATION`, `ERROR_STORM`).
- **Signature Visualizations**: Exports feature heatmaps, model coefficient weights, and confusion matrices.

---

## 📂 Repository Structure

```
├── drain3.ini                   # Configuration for the Drain3 Template Miner
├── drain_state.bin              # Saved state of the trained Drain3 parser
├── known_log_templates.json     # Saved list of discovered template IDs
├── process_telemetry.py         # Step 1: Drain3 training and feature engineering
├── classify_telemetry.py        # Step 2: Classifier training and heatmap visualization
├── inspect_data.py              # Helper utility to inspect telemetry logs
├── train_featured.csv           # Engineered training matrix
├── test_featured.csv            # Engineered testing matrix
├── telemetry_signatures.png     # Visualizing average features per failure mode
├── model_coefficients.png       # Visualizing logistic regression coefficient weights
└── confusion_matrix.png         # Classifier performance metrics
```

---

## 🛠️ Setup & Execution

### 1. Install Dependencies
Ensure you have Python 3.8+ installed, then install the required libraries:
```bash
pip install pandas numpy scikit-learn drain3 matplotlib seaborn
```

### 2. Feature Engineering Pipeline
Execute the telemetry processing script. This splits the data, trains the Drain3 parser, extracts features, and saves the datasets:
```bash
python process_telemetry.py
```

### 3. Classification & Visualization
Train the classification algorithms and generate the signature heatmaps:
```bash
python classify_telemetry.py
```

---

## 📈 Model Performance

The engineered features provide exceptionally clean decision boundaries:

- **Random Forest Classifier**: **100.00%** Test Accuracy
- **Logistic Regression Classifier**: **99.98%** Test Accuracy

### Classification Report (Test Set)
```
                    precision    recall  f1-score   support

        BAD_DEPLOY       1.00      1.00      1.00       312
    CACHE_STAMPEDE       1.00      1.00      1.00       312
 CASCADING_FAILURE       1.00      1.00      1.00       312
    CPU_SATURATION       1.00      1.00      1.00       312
       DB_SLOWDOWN       1.00      1.00      1.00       312
DEPENDENCY_TIMEOUT       1.00      1.00      1.00       312
DISK_IO_SATURATION       1.00      1.00      1.00       312
       ERROR_STORM       1.00      1.00      1.00       312
     LATENCY_SPIKE       1.00      1.00      1.00       312
       MEMORY_LEAK       1.00      1.00      1.00       312
              NONE       1.00      1.00      1.00       312
      QUEUE_BACKUP       1.00      1.00      1.00       312
       RETRY_STORM       1.00      1.00      1.00       312

          accuracy                           1.00      4056
```

---

## 🎨 Visualizations

### 1. Telemetry Feature Signatures (`telemetry_signatures.png`)
Shows the mean standardized value (z-score) of each feature for each failure mode. It clearly highlights unique system signatures:
- **`MEMORY_LEAK`** maps directly to spikes in `heap` and `gc_p99`.
- **`CPU_SATURATION`** correlates with high `cpu` usage.
- **`ERROR_STORM`** features abnormal spikes in `err` and `http5xx` counts.

### 2. Logistic Regression Coefficients (`model_coefficients.png`)
Visualizes the decision-making weights of the linear classifier. X-axis represents the 22 features and Y-axis represents the failure modes. Red squares indicate a strong positive association, while blue squares indicate counter-indicators.

### 3. Confusion Matrix (`confusion_matrix.png`)
A standard confusion matrix validating clean separations on all 4,056 validation trials.
