import pandas as pd
import re

csv_path = r"c:\Users\ASUS\Downloads\telemetry_logs.csv"
df = pd.read_csv(csv_path)

print("Columns in CSV:", df.columns.tolist())
print("Total rows:", len(df))
print("\nUnique failure modes and their counts:")
print(df["failure_mode"].value_counts())

print("\nFirst 10 rows:")
print(df.head(10))

print("\nLog level distribution:")
print(df["log_level"].value_counts())

print("\nSample log messages from different failure modes:")
for mode in df["failure_mode"].unique():
    sample = df[df["failure_mode"] == mode]["log_message"].iloc[0] if len(df[df["failure_mode"] == mode]) > 0 else "N/A"
    print(f"- {mode}: {sample}")

print("\nException type counts:")
print(df["exception_type"].value_counts(dropna=False))
