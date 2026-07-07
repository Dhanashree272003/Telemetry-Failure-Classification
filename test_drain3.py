import pandas as pd
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

csv_path = r"c:\Users\ASUS\Downloads\telemetry_logs.csv"
df = pd.read_csv(csv_path)

config = TemplateMinerConfig()
config.load("telemetry_analysis/drain3.ini")
miner = TemplateMiner(config=config)

# Let's add some log messages
for log_msg in df["log_message"].unique():
    result = miner.add_log_message(log_msg)

print(f"Total log messages parsed: {len(df['log_message'].unique())}")
print(f"Total clusters: {len(miner.drain.clusters)}")
for cluster in miner.drain.clusters:
    print(f"Cluster ID: {cluster.cluster_id}, Size: {cluster.size}, Template: {cluster.get_template()}")
