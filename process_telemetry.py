import os
import re
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

# Paths
CSV_PATH = r"c:\Users\ASUS\Downloads\telemetry_logs.csv"
OUTPUT_DIR = r"C:\Users\ASUS\.gemini\antigravity-ide\scratch\telemetry_analysis"
DRAIN_CONFIG_PATH = os.path.join(OUTPUT_DIR, "drain3.ini")
DRAIN_STATE_PATH = os.path.join(OUTPUT_DIR, "drain_state.bin")
KNOWN_TEMPLATES_PATH = os.path.join(OUTPUT_DIR, "known_log_templates.json")
TRAIN_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "train_featured.csv")
TEST_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "test_featured.csv")

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    print("Step 1: Loading raw telemetry data...")
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} rows.")

    print("\nStep 2: Splitting data into 80-20 Train/Test ratio (Stratified by failure_mode)...")
    # Stratified split ensures each failure mode is present in both sets in an 80-20 ratio
    df_train, df_test = train_test_split(
        df, 
        test_size=0.2, 
        random_state=42, 
        stratify=df['failure_mode']
    )
    print(f"Training set shape: {df_train.shape}")
    print(f"Testing set shape: {df_test.shape}")
    
    print("\nTraining set failure mode distribution:")
    print(df_train['failure_mode'].value_counts())
    print("\nTesting set failure mode distribution:")
    print(df_test['failure_mode'].value_counts())

    print("\nStep 3: Training Drain3 Template Miner on the Training Set...")
    config = TemplateMinerConfig()
    if os.path.exists(DRAIN_CONFIG_PATH):
        config.load(DRAIN_CONFIG_PATH)
        print(f"Loaded Drain3 config from {DRAIN_CONFIG_PATH}")
    else:
        print("Drain3 config not found. Using default config.")

    from drain3.file_persistence import FilePersistence
    persistence_handler = FilePersistence(DRAIN_STATE_PATH)
    miner = TemplateMiner(persistence_handler=persistence_handler, config=config)
    
    # Train only on training log messages
    for log_msg in df_train['log_message']:
        miner.add_log_message(str(log_msg))
        
    known_template_ids = {c.cluster_id for c in miner.drain.clusters}
    print(f"Training completed. Discovered {len(known_template_ids)} template clusters.")
    
    # Save the Drain3 state and known template IDs
    miner.save_state("training_completed")
    with open(KNOWN_TEMPLATES_PATH, 'w') as f:
        json.dump(list(known_template_ids), f, indent=4)
    print(f"Saved Drain3 state to {DRAIN_STATE_PATH} and templates to {KNOWN_TEMPLATES_PATH}")

    # Set of known template IDs for feature extraction
    known_template_ids_set = set(known_template_ids)

    print("\nStep 4: Defining Feature Engineering Pipeline...")
    
    # Severity mapping
    severity_map = {
        'INFO': 1,
        'WARN': 2,
        'WARNING': 2,
        'ERROR': 3,
        'CRITICAL': 4
    }
    
    # Regex pattern to extract key-value metrics from log message
    # e.g., cpu=39%, p99=122ms, err=0.78%, heap=513MB, thread_pool=8
    metric_pattern = re.compile(r"([a-zA-Z0-9_]+)=([0-9.]+)(?:%|MB|ms)?")
    
    # List of all expected metrics to ensure fixed column structure in featured matrix
    metrics_columns = [
        'cache_miss', 'cpu', 'db_p99', 'disk_read', 'err', 'gc_p99', 
        'heap', 'http5xx', 'iops', 'p99', 'queue_lag', 'retry_cnt', 
        'rps', 'thread_pool', 'upstream_timeout'
    ]

    def extract_features(df_partition, partition_name="dataset"):
        features_list = []
        for idx, row in df_partition.iterrows():
            log_msg = str(row['log_message'])
            log_lvl = str(row['log_level'])
            exception_type = row['exception_type']
            
            # --- 1. Extract Drain3 Parameters (7 features) ---
            # Match message against existing clusters
            matched_cluster = miner.match(log_msg)
            
            if matched_cluster is not None:
                template_id = matched_cluster.cluster_id
                template_cluster_size = matched_cluster.size
                log_has_novel_template = 1 if template_id not in known_template_ids_set else 0
            else:
                template_id = -1
                template_cluster_size = 0
                log_has_novel_template = 1
                
            log_max_severity = severity_map.get(log_lvl.upper(), 0)
            log_critical_count = 1 if log_lvl.upper() == 'CRITICAL' else 0
            log_has_exception = 1 if pd.notna(exception_type) and str(exception_type).strip() != "" else 0
            log_count = 1
            
            # --- 2. Extract Original Metrics (15 features) ---
            metrics_dict = {m: 0.0 for m in metrics_columns}
            matches = metric_pattern.findall(log_msg)
            for key, val in matches:
                if key in metrics_dict:
                    metrics_dict[key] = float(val)
            
            # Combine all features
            row_features = {
                # Metadata / Target
                'episode_id': row['episode_id'],
                'service': row['service'],
                'elapsed_s': row['elapsed_s'],
                'timestamp': row['timestamp'],
                'failure_mode': row['failure_mode'],
                
                # Drain3 & Log Parameters (7 features)
                'log_count': log_count,
                'log_max_severity': log_max_severity,
                'log_critical_count': log_critical_count,
                'log_has_exception': log_has_exception,
                'log_has_novel_template': log_has_novel_template,
                'template_id': template_id,
                'template_cluster_size': template_cluster_size,
            }
            
            # Add original metrics (15 features)
            row_features.update(metrics_dict)
            features_list.append(row_features)
            
        return pd.DataFrame(features_list)

    print("Engineering features for the Training Set...")
    train_featured = extract_features(df_train, "train")
    print("Engineering features for the Testing Set...")
    test_featured = extract_features(df_test, "test")

    print("\nStep 5: Saving Featured Matrices...")
    train_featured.to_csv(TRAIN_OUTPUT_PATH, index=False)
    test_featured.to_csv(TEST_OUTPUT_PATH, index=False)
    print(f"Saved Training Featured Matrix to {TRAIN_OUTPUT_PATH}")
    print(f"Saved Testing Featured Matrix to {TEST_OUTPUT_PATH}")

    # Print summary information
    print("\nFeature matrix overview:")
    feature_cols = [
        'log_count', 'log_max_severity', 'log_critical_count', 'log_has_exception', 
        'log_has_novel_template', 'template_id', 'template_cluster_size'
    ] + metrics_columns
    print(f"Total features extracted: {len(feature_cols)}")
    print(f"Features: {feature_cols}")
    
    # Check novel template detection
    train_novel_count = train_featured['log_has_novel_template'].sum()
    test_novel_count = test_featured['log_has_novel_template'].sum()
    print(f"\nNovel templates detected in Train: {train_novel_count} (expected 0 if fully trained)")
    print(f"Novel templates detected in Test: {test_novel_count}")

    print("\nSuccess! Processing completed successfully.")

if __name__ == "__main__":
    main()
