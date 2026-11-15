# ML Practice: Machine Learning & Deep Learning, End to End

Hands-on practice of core ML and DL algorithms. Each module uses one lightly-explored, real-world dataset and goes through a full project workflow: theory, EDA, preprocessing, modeling, evaluation, and a written report.

## Modules

| # | Algorithm | Dataset | Status |
|---|---|---|---|
| 01 | [Linear Regression + Ridge/Lasso](01_Linear_Regression/) | [Infrared Thermography Temperature (UCI #925)](https://archive.ics.uci.edu/dataset/925/infrared+thermography+temperature+dataset): predicting oral temperature from facial thermal images | In progress: Stage 1 (EDA) done |
| 02 | Logistic Regression | TBD | Planned |
| 03 | K-Nearest Neighbors | TBD | Planned |
| 04 | Naive Bayes | TBD | Planned |
| 05 | Support Vector Machines | TBD | Planned |
| 06 | Decision Trees | TBD | Planned |
| 07 | Random Forest | TBD | Planned |
| 08 | Gradient Boosting (XGBoost / LightGBM) | TBD | Planned |
| 09 | Clustering (K-Means, DBSCAN, Hierarchical) | TBD | Planned |
| 10 | PCA & Dimensionality Reduction | TBD | Planned |
| 11 | Neural Networks (NumPy → Keras → PyTorch) | TBD | Planned |
| 12 | Convolutional Neural Networks | TBD | Planned |
| 13 | RNN / LSTM | TBD | Planned |
| 14 | Transformers | TBD | Planned |

## Workflow used in every module

1. **Theory:** intuition, math, assumptions, trade-offs
2. **Problem framing:** target, metric, what a costly error looks like
3. **EDA & visualization:** data quality checks, distributions, correlations
4. **Preprocessing:** train/test split, imputation, encoding, scaling with scikit-learn Pipelines (no data leakage)
5. **Baseline:** a simple reference model to beat
6. **Modeling & tuning:** cross-validation, hyperparameter search
7. **Evaluation & error analysis:** metrics, residuals, performance on important subgroups
8. **Report:** README with decisions, findings, limitations

## Tech stack

- **Data:** pandas, NumPy
- **Visualization:** matplotlib, seaborn
- **Classical ML:** scikit-learn, statsmodels
- **Boosting (planned):** XGBoost, LightGBM
- **Deep learning (planned):** PyTorch, Keras
- **Tooling:** uv (environments), Git/GitHub, Jupyter

## How to run

```
uv sync                  # installs the exact dependencies from pyproject.toml / uv.lock
uv run jupyter lab       # opens Jupyter using the project environment
```

Then open the notebook inside any module folder.