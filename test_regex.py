import pandas as pd
import re

csv_path = r"c:\Users\ASUS\Downloads\telemetry_logs.csv"
df = pd.read_csv(csv_path)

metric_pattern = re.compile(r"([a-zA-Z0-9_]+)=([0-9.]+)(?:%|MB|ms)?")

all_metrics = set()
parsed_rows = []

for idx, row in df.iterrows():
    log_msg = str(row["log_message"])
    matches = metric_pattern.findall(log_msg)
    row_metrics = {}
    for key, val, in matches:
        row_metrics[key] = float(val)
        all_metrics.add(key)
    parsed_rows.append(row_metrics)

print("All extracted metrics keys:")
print(sorted(list(all_metrics)))

metrics_df = pd.DataFrame(parsed_rows).fillna(0.0)
print("\nShape of metrics dataframe:", metrics_df.shape)
print("\nFirst 5 rows of metrics dataframe:")
print(metrics_df.head())
