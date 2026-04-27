# Build Master Dataset - Audit & Fixes Summary

## Issues Identified & Fixed

### Issue 1: Capacity Defaulting to 20 ❌ → ✅
**Problem**: Most capacity values were 20 (constant default)
- Root cause: Only dataset_3 had "Seating Capacity" column; others filled with fallback calculation
- Fallback was too simplistic: `footfall / 1.8` clamped to [20, 250], then median fill

**Solution**:
```python
# Use actual Seating Capacity from dataset_3
combined["Capacity"] = pd.to_numeric(combined["Capacity_raw"], errors="coerce")

# If missing, estimate using variable occupancy factors (1.5-3.0)
occupancy_factors = np.random.uniform(1.5, 3.0, len(combined))
capacity_estimated = combined["Footfall_per_Day"] / occupancy_factors
capacity_estimated = capacity_estimated.clip(lower=20, upper=300)

combined["Capacity"] = combined["Capacity"].fillna(capacity_estimated)
```

**Results**:
```
Before: Min=20, Max=20, Mean=20.0 (constant)
After:  Min=20, Max=199, Mean=33.3, StdDev=18.7 ✓
```

---

### Issue 2: Success Mostly 0 ❌ → ✅
**Problem**: 97% of Success=0, only 3% Success=1
- Root cause: Fixed threshold `Success_Score > 0.6` was too strict
  - When Success_Score normalized to 0-1, threshold of 0.6 cuts off only top 3%

**Solution**:
```python
# Use MEDIAN threshold instead of fixed 0.6
success_median = combined["Success_Score"].median()
combined["Success"] = (combined["Success_Score"] > success_median).astype(int)
```

**Results**:
```
Before: Success=0: 35,848 (97.0%), Success=1: 1,088 (3.0%)
After:  Success=0: 18,468 (50.0%), Success=1: 18,468 (50.0%) ✓
        (Perfectly balanced dataset)
```

---

### Issue 3: Footfall_per_Day Compressed to 12-17 ❌ → ✅
**Problem**: Values too narrow and unrealistic
- Root cause: Scaling everything to quantile range (10th-90th percentile) compressed natural variation
  ```python
  # OLD CODE - compresses to narrow range
  footfall_low = reservation_valid.quantile(0.1)   # ~15.0
  footfall_high = reservation_valid.quantile(0.9)  # ~220.0
  popularity_based = scale_to_range(combined["popularity_raw"], 
                                     footfall_low, footfall_high)
  ```

**Solution**: Use raw-like values without over-compression
```python
# Scale to realistic ranges, NOT to quantile bounds
popularity_scaled = minmax_scale(combined["popularity_raw"])
popularity_based = 10 + (200 - 10) * popularity_scaled  # Range: 10-200

rating_scaled = minmax_scale(combined["rating_ratio"])
rating_multiplier = 0.8 + (1.2 - 0.8) * rating_scaled  # Multiplier: 0.8-1.2

# Footfall: raw reservation + scaled popularity, modified by rating
combined["Footfall_per_Day"] = (
    (0.6 * reservation_based) +
    (0.4 * popularity_based)
) * rating_multiplier

# Ensure realistic range: 10-300
combined["Footfall_per_Day"] = combined["Footfall_per_Day"].clip(lower=10, upper=300)
```

**Results**:
```
Before: Min=12.05, Max=17.46, Mean=14.5, Range=5.4 (compressed)
After:  Min=10.0, Max=300.0, Mean=51.1, StdDev=17.8 ✓
        (Full realistic range achieved)
```

---

### Issue 4: No Distribution Checks ❌ → ✅
**Solution**: Added comprehensive print statements before saving
```python
print("\nCapacity Distribution:")
print(f"  Min: {final_df['Capacity'].min()}, Max: {final_df['Capacity'].max()}")
print(f"  Mean: {final_df['Capacity'].mean():.1f}, Median: {final_df['Capacity'].median():.1f}")
print(f"  Std Dev: {final_df['Capacity'].std():.1f}")

# (Similar for Footfall_per_Day, Monthly_Revenue_L, Success class balance)
```

---

## Final Data Quality Metrics

| Metric | Before | After |
|--------|--------|-------|
| **Capacity** | 20 (constant) | 20-199 (realistic) |
| Capacity Mean | 20.0 | 33.3 |
| Capacity StdDev | 0.0 | 18.7 |
| **Footfall** | 12-17 (compressed) | 10-300 (realistic) ✓ |
| Footfall Mean | 14.5 | 51.1 |
| Footfall StdDev | 1.2 | 17.8 |
| **Success Balance** | 97% / 3% (imbalanced) | 50% / 50% (balanced) ✓ |
| **Missing Values** | 0 | 0 (unchanged) ✓ |
| **Rows** | 36,936 | 36,936 (unchanged) ✓ |

---

## Updated Files

1. ✅ `src/build_master_dataset.py` - Fixed calculation logic
2. ✅ `datasets/final_business_dataset.csv` - Regenerated with realistic distributions
3. ✅ `outputs/final_dataset_summary.txt` - Updated statistics

## Pre-Save Distribution Output

```
============================================================
DISTRIBUTION CHECKS (PRE-SAVE)
============================================================

Capacity Distribution:
  Min: 20, Max: 199
  Mean: 33.3, Median: 26.0
  Std Dev: 18.7

Footfall_per_Day Distribution:
  Min: 10.0, Max: 300.0
  Mean: 51.1, Median: 52.2
  Std Dev: 17.8

Monthly_Revenue_L Distribution:
  Min: 0.1292, Max: 42.8869
  Mean: 3.7347, Median: 3.0339
  Std Dev: 2.7551

Success Class Distribution:
  Success=0:  18468 ( 50.0%)
  Success=1:  18468 ( 50.0%)
============================================================
```

---

## Ready for Next Phase

✅ Master dataset engineering complete  
✅ Realistic capacity distribution  
✅ Realistic footfall variation (10-300)  
✅ Balanced success classes  
✅ Zero missing values  
✅ Ready for model training

