# Dataset Documentation: FreshRetailNet-50K for SmartRetrain

## 1. Provenance, Citation & License
* **Dataset Name:** FreshRetailNet-50K
* **Publisher / Authors:** Dingdong Limited (*Dingdong-Inc*)
* **Scientific Reference:** *FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset for Latent Demand Recovery and Forecasting in Fresh Retail* (arXiv:2505.16319)
* **Official Repository:** [Hugging Face: Dingdong-Inc/FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K)
* **License:** Creative Commons Attribution 4.0 International (**CC-BY-4.0**)

---

## 2. Full Raw Dataset Specifications (Local Measurement)

The raw benchmark files are stored locally in `data/raw/` and excluded from Git tracking via `.gitignore`:

| File | File Size | Row Count | Columns | Date Range (`dt`) | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `train.parquet` | 101.51 MB | 4,500,000 | 19 | `2024-03-28` to `2024-06-25` (90 days) | 50,000 store-product series over 90 days |
| `eval.parquet` | 8.05 MB | 350,000 | 19 | `2024-06-26` to `2024-07-02` (7 days) | Subsequent week holdout test |

* **Temporal Alignment:** 0 days overlap between train and eval splits (strict chronological separation).
* **Missing Values:** 0 null values across all 4.85 million records.
* **Internal Ordering:** Raw Parquet rows are blocked by store-product time series (90 consecutive days per series), rather than globally sorted by date.

---

## 3. Development Sample (`sample_freshretail_50k.csv`)

To enable fast, responsive, and reproducible development on laptop hardware without loading multi-million row Parquet files into memory, a structured development sample was generated:

* **File Location:** `data/raw/sample_freshretail_50k.csv`
* **File Size:** 2.02 MB (2,122,693 bytes)
* **Total Rows:** Exactly **49,950** rows
* **Total Columns:** **12** columns (11 prediction-time features + 1 target)
* **Distinct Series:** **555** complete `(store_id, product_id)` pairs, each with all 90 dates
* **Date Range:** `2024-03-28` to `2024-06-25` (all 90 unique dates represented)
* **Chronological Structure:** Perfectly balanced panel (exactly 555 rows per date), sorted by `dt` (primary), `store_id` (secondary), and `product_id` (tertiary).
* **Missing Values:** 0 null values across all columns.
* **Duplicate Rows:** 0 duplicates on composite key `(dt, store_id, product_id)`.

---

## 4. Target Definition & Hourly vs. Daily Rates

### Ground-Truth Target Derivation
The binary target is derived from the official operating-hours out-of-stock counter:
$$\text{is\_stockout} = (\texttt{stock\_hour6\_22\_cnt} > 0).\text{astype}(\text{int})$$
This indicates whether a given store-SKU pair experienced $\ge 1$ hour of stockout during store operating hours (06:00 to 22:00) on day `dt`.

### Mathematical Reconciliation: Hourly vs. Daily Rates
The Dingdong paper reports approximately **"~20% organically occurring stockout data"**. This is reconciled mathematically:
1. **Hourly Level (Full Dataset):**
   * Total operating hours observed: $4{,}500{,}000 \text{ days} \times 16 \text{ hours} = 72{,}000{,}000 \text{ hours}$.
   * Total stockout hours: $14{,}312{,}238 \text{ hours}$.
   * Mean stockout hours per day: $3.18$ hours out of $16$ operating hours.
   * **Overall Hourly Stockout Rate:** $\mathbf{19.88\%} \approx \mathbf{20\%}$.
2. **Daily Binary Level:**
   * Full Training Split (`train.parquet`, $N = 4{,}500{,}000$):
     * Class 0 (In-Stock, `cnt == 0`): $2{,}507{,}994$ (**55.73%**)
     * Class 1 (Stockout, `cnt > 0`): $1{,}992{,}006$ (**44.27%**)
   * Development Sample (`sample_freshretail_50k.csv`, $N = 49{,}950$):
     * Class 0 (In-Stock): $27{,}334$ (**54.72%**)
     * Class 1 (Stockout): $22{,}616$ (**45.28%**)

*Domain Context:* In fresh grocery retail, fresh goods (leafy greens, fruits, fresh meat) are stocked conservatively each morning to minimize overnight spoilage. Retailers deliberately allow inventory to run out toward closing time (19:00–22:00, where stockout rates reach 26%), while morning replenishment keeps 06:00 AM stockouts $<2\%$. An item stocking out for 2–3 hours in late evening results in a daily binary label of `1`.

---

## 5. Feature Selection & Defensible Prediction-Time Policy

The intended prediction time is **06:00 AM on date `dt`**, predicting whether an SKU will stock out later that day.

### Retained Prediction-Time Features (11 Features + Target)
1. `dt`: Calendar date (`YYYY-MM-DD`).
2. `store_id`, `product_id`, `city_id`: Entity identifiers (fixed attributes).
3. `management_group_id`, `first_category_id`, `second_category_id`, `third_category_id`: Product taxonomy hierarchy (static metadata).
4. `discount`: Commercial discount rate determined before store opening.
5. `holiday_flag`: Calendar holiday indicator known in advance.
6. `activity_flag`: Commercial promotional campaign indicator scheduled in advance.
7. `is_stockout`: Binary target label.

### Excluded Features & Justification
1. **Contemporaneous Sales & Stock Counters (Strict Leakage Prevention):**
   * `stock_hour6_22_cnt`: Direct source of target label.
   * `hours_stock_status`: Hourly ground-truth stock status during the day.
   * `hours_sale`: Contemporaneous hourly sales realized during the day.
   * `sale_amount`: Total daily sales. Sales are censored during stockouts; exposing realized daily sales creates severe lookahead leakage and backwards causal reasoning.
2. **Weather Measurements (Operational Realism):**
   * `precpt`, `avg_temperature`, `avg_humidity`, `avg_wind_level`: In this dataset, these represent end-of-day realized weather observations rather than verified 06:00 AM weather forecasts. Because the documentation does not confirm they were available as forecasts prior to store opening, they are excluded from the model-ready sample to preserve causal integrity.

---

## 6. Sampling Limitations

* **Convenience Cohort:** This development sample comprises the first 555 complete 90-day series encountered in `train.parquet`.
* **Not Proven Representative:** It has **not** been established that these 555 series are statistically representative of the entire population across all 18 cities, 898 stores, or 865 SKUs. It serves strictly as a lightweight, clean, and balanced panel for developing and validating Iteration 1 pipeline components on laptop hardware.

---

## 7. How to Reproduce the Development Sample

From the project root directory, run:
```powershell
python create_sample.py
```
This reads `data/raw/train.parquet`, deterministically selects the 555 complete 90-day series, excludes leakage/weather fields, and outputs `data/raw/sample_freshretail_50k.csv` (49,950 rows).
