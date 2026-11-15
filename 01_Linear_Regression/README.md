# Linear Regression: Predicting Oral Temperature from Thermal Images

## Dataset

Data comes from an FDA fever-screening study ([UCI #925 – Infrared Thermography Temperature](https://archive.ics.uci.edu/dataset/925/infrared+thermography+temperature+dataset)). The task is to predict a person's oral temperature from thermal-camera readings of their face, plus room conditions and demographics.

- **Size:** 1,020 rows, 33 features + 2 targets (`SubjectID` is kept separately by `ucimlrepo` and is not used)
- **Features:** 3 categorical (Gender, Age, Ethnicity) and 30 numeric (room conditions + facial temperature readings)
- **Targets:** oral temperature in fast mode (`aveOralF`) or monitor mode (`aveOralM`)
- **Target used:** `aveOralM`

## Data quality issues & decisions

| Issue | Decision | Why |
|---|---|---|
| `aveOralF` is a second measurement of the same oral temperature | Dropped | Data leakage: it nearly reveals the target and isn't available at screening time |
| UCI says "no missing values," but `Distance` has 2 nulls | Dropped the 2 rows | Only 0.2% of data; metadata can't be trusted without checking |
| `Distance` = 79 at row 97 (typical range 0.54–0.92 m) | Set to NaN; will fill with the **training-set median** after the split | Likely a typo for 0.79, but we didn't collect the data, so we don't guess; median is robust to outliers |
| Age bin `21-30` (10 rows) overlaps `21-25` and `26-30` | Dropped the 10 rows | ~1% of data, vs. merging bins, which would blur the 21-25 / 26-30 distinction for 422 subjects (~42%) |
| Ethnicity "American Indian or Alaskan Native" has only 4 subjects | Kept; watch at the train/test split | A rare category may land entirely in train or test |
| `T_offset1` has negative values | Kept | Normal: it's the set vs. measured blackbody temperature difference, so it can go either way |

**Final shape after cleaning:** 1,008 rows × 34 columns (33 features + `aveOralM`)

## Key findings

**Target distribution**
- Range 35.5–40.3 °C, median 36.9 °C
- Right-skewed: most values cluster around 36.9–37.0 °C, with a long tail of fever cases
- **10.9%** of subjects are at or above 37.5 °C (computed on 1,018 rows, before the Age drop)

**Correlation with `aveOralM`**

| Region | Features | Correlation |
|---|---|---|
| Whole-face max | `T_Max1` | **0.85** (strongest) |
| Inner eye corners | `canthiMax1`, `canthi4Max1` | ~0.78 |
| Mouth | `T_OR1`, `T_OR_Max1` | ~0.77 |
| Forehead | `T_FH*` features | 0.46–0.64 |
| Environment | `T_atm`, `Humidity`, `Distance`, `T_offset1` | −0.07 to 0.14 |

- Eye-region readings track oral temperature better than forehead readings.
- Environment features have low correlation but are **kept**: room temperature changes the skin temperature the camera reads, so these features can correct the face readings when combined with them. They will be tested in the model, not dropped on correlation alone.

**Multicollinearity**
- The heatmap shows three highly correlated blocks:
  - **Eyes** (~16 features)
  - **Forehead** (7 features)
  - **Mouth** (2 features)
- Features within a block are near-copies, so plain linear regression coefficients will be unstable. Plan: check VIF, then compare with Ridge/Lasso.

**Demographics**
- Gender: 605 female, 413 male
- Ethnicity: White 504, Asian 260, Black or African-American 143, Hispanic/Latino 57, Multiracial 50, American Indian or Alaskan Native 4

## Limitations

- **Age bias:** ~87% of subjects are 25 or younger. Results may not generalize to older people.
- **Few fever cases:** only ~11% are at or above 37.5 °C. The model will likely underpredict high temperatures, which is the most costly error for fever screening. Error will be reported separately for the ≥ 37.5 °C group.

## Next steps

1. **Stage 2:**
   - Apply the cleaning decisions and split train/test
   - Impute `Distance`; encode Age (ordinal), Gender and Ethnicity (one-hot); scale numeric features
   - Do all of this in a scikit-learn Pipeline
2. **Baseline and linear regression:** evaluate with cross-validation.
3. **Ridge/Lasso:** compare against plain linear regression.
4. **Benchmark:** compare against the published linear regression RMSE of 0.2545 °C.

## How to run

```
uv sync                  # installs the exact dependencies listed in pyproject.toml / uv.lock
uv run jupyter lab       # opens Jupyter using the project environment
```
Then open `01_linear_regression/eda.ipynb`.