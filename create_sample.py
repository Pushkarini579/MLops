import os
import pyarrow.parquet as pq
import pandas as pd

train_path = "data/raw/train.parquet"
output_path = "data/raw/sample_freshretail_50k.csv"

# Model-ready features available at 06:00 AM prediction time:
# - Identifiers & Hierarchy (known before store opening)
# - Commercial / Calendar features (determined before store opening)
# - Target source (used only to derive is_stockout, then dropped)
# Note: Weather measurements (realized daily values) and contemporaneous sales/status are excluded.
cols = [
    'dt', 'store_id', 'product_id', 'city_id',
    'management_group_id', 'first_category_id', 'second_category_id', 'third_category_id',
    'discount', 'holiday_flag', 'activity_flag',
    'stock_hour6_22_cnt'
]

train_pq = pq.ParquetFile(train_path)

# Read the first 50 row groups (50,000 rows)
df_raw = train_pq.read_row_groups(list(range(50)), columns=cols).to_pandas()

# Deterministically retain only the 555 complete 90-day (store_id, product_id) series
series_counts = df_raw.groupby(['store_id', 'product_id'], sort=False).size()
complete_series_keys = series_counts[series_counts == 90].index

df_sample = df_raw[df_raw.set_index(['store_id', 'product_id']).index.isin(complete_series_keys)].copy()

# Ground-truth binary target: did product experience >=1 stockout hour during operating hours?
df_sample['is_stockout'] = (df_sample['stock_hour6_22_cnt'] > 0).astype(int)

# Exclude target source to prevent direct leakage
df_sample = df_sample.drop(columns=['stock_hour6_22_cnt'])

# Sort chronologically by dt, then by store_id and product_id
df_sample = df_sample.sort_values(by=['dt', 'store_id', 'product_id']).reset_index(drop=True)

# Save to destination CSV
os.makedirs("data/raw", exist_ok=True)
df_sample.to_csv(output_path, index=False)

file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
print(f"Sample generated: {output_path}")
print(f"Rows: {len(df_sample):,}, Columns: {len(df_sample.columns)}, Size: {file_size_mb:.2f} MB")
print(f"Date range: {df_sample['dt'].min()} to {df_sample['dt'].max()} ({df_sample['dt'].nunique()} dates)")
print(f"Distinct series: {df_sample.groupby(['store_id', 'product_id']).ngroups} (all with 90 dates)")
print(f"Target distribution: Class 0 = {(df_sample['is_stockout'] == 0).sum():,} ({(df_sample['is_stockout'] == 0).mean()*100:.2f}%), "
      f"Class 1 = {(df_sample['is_stockout'] == 1).sum():,} ({(df_sample['is_stockout'] == 1).mean()*100:.2f}%)")
