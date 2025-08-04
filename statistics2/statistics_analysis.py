import json
import pandas as pd
import numpy as np

# Load statistics
with open('statistics.json', 'r') as f:
    stats = json.load(f)

# Convert to DataFrame
df = pd.DataFrame.from_dict(stats, orient='index')
df['Image'] = df.index

# Identify error columns
error_cols = [col for col in df.columns if 'difference' in col]

# Pose types
pose_types = df['Pose'].unique()

# --- Summary Tables ---
for pose in pose_types:
    pose_df = df[df['Pose'] == pose]
    summary = pose_df[error_cols].agg(['mean', 'std', 'min', 'max'])
    print(f"\n=== {pose} Pose Error Summary ===")
    print(summary.T)

# --- Overall Summary Table ---
print("\n=== Overall Error Summary ===")
overall_summary = df[error_cols].agg(['mean', 'std', 'min', 'max'])
print(overall_summary.T)

# --- Outlier Detection Table ---
def detect_outliers(series, threshold=3):
    mean = series.mean()
    std = series.std()
    return series[(np.abs(series - mean) > threshold * std)]

outlier_report = {}
for col in error_cols:
    outliers = detect_outliers(df[col])
    if not outliers.empty:
        outlier_report[col] = outliers.index.tolist()

print("\n=== Outlier Report (values > 3 std from mean) ===")
for col, imgs in outlier_report.items():
    print(f"{col}: {len(imgs)} outliers: {imgs}")

