# Customer Churn Prediction with Classical Machine Learning

This project predicts telecom customer churn with an end-to-end classical machine learning workflow: raw-data inspection, cleaning, exploratory analysis, model training, evaluation, and business interpretation.

The repository compares three supervised learning algorithms on the same churn dataset:

- Decision Tree
- Logistic Regression
- K-Nearest Neighbors (KNN)

The final business recommendation is the Decision Tree model because it offers the best balance between recall, F1 score, and explainability.

## Project Snapshot

| Item | Value |
| --- | --- |
| Domain | Telecom / customer retention |
| Problem type | Binary classification |
| Target | `Churn` (`Yes` / `No`) |
| Dataset size | 7,043 customers |
| Raw columns | 21 |
| Cleaned columns | 20 |
| Stack | Python, pandas, matplotlib, scikit-learn |
| Final presentation | [`outputs/ML_Projet_Churn.pptx`](outputs/ML_Projet_Churn.pptx) |

## Why This Project Matters

Customer churn has direct business impact: losing existing customers increases acquisition pressure, revenue volatility, and retention cost.

This project is relevant because it combines:

- a real business classification problem,
- structured preprocessing,
- model comparison with clear metrics,
- and interpretable outputs that non-technical stakeholders can understand.

## Dataset and Business Goal

The project uses the **Telco Customer Churn** dataset. Each row represents one customer, and each column describes customer profile, subscribed services, billing information, or churn outcome.

The goal is to answer a practical business question:

> Which customers are most likely to leave, and which factors drive that risk?

## Workflow

1. **Inspect the raw dataset**  
   [`src/load_churn.py`](src/load_churn.py) loads the CSV and prints shape, columns, data types, missing values, and target distribution.

2. **Clean the data**  
   [`src/01_clean_churn.py`](src/01_clean_churn.py) removes `customerID`, trims noisy text values, and converts `TotalCharges` to numeric format.

3. **Explore the data**  
   [`src/02_eda_churn.py`](src/02_eda_churn.py) generates descriptive statistics and visualizations for churn distribution, contract type, tenure, and monthly charges.

4. **Train and evaluate models**  
   The repository trains three models on the cleaned dataset:
   - [`src/03_model_churn.py`](src/03_model_churn.py) for Decision Tree
   - [`src/04_logistic_regression_churn.py`](src/04_logistic_regression_churn.py) for Logistic Regression
   - [`src/05_knn_churn.py`](src/05_knn_churn.py) for KNN

5. **Compare results and interpret the business impact**  
   Model metrics, predictions, and charts are saved under [`reports/`](reports).

## Models and Results

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 0.754 | 0.525 | 0.791 | 0.631 | 0.831 |
| Logistic Regression | 0.740 | 0.506 | 0.783 | 0.615 | 0.841 |
| KNN | 0.784 | 0.596 | 0.583 | 0.589 | 0.827 |

### Interpretation

- **KNN** achieved the best accuracy.
- **Logistic Regression** achieved the best ROC AUC.
- **Decision Tree** achieved the best recall and F1 score.

For churn prediction, recall and F1 are especially important because missing at-risk customers can be more costly than a small drop in accuracy. That is why the Decision Tree is the most defensible final choice for this project.

## Business Insights

The strongest churn signals in this project are:

- **Month-to-month contracts**
- **Low customer tenure**
- **Fiber optic internet service**
- **Higher monthly charges**

These findings are useful for retention teams because they can guide targeted interventions such as loyalty offers, onboarding improvement, or contract strategy.

## Visual Outputs

### Exploratory Data Analysis Dashboard

![EDA Dashboard](reports/figures/eda_dashboard.png)

### Logistic Regression ROC Curve

![Logistic ROC Curve](reports/figures/logistic_regression_roc_curve.png)

## Repository Structure

```text
kaggle_data/
|-- data/
|   |-- raw/
|   `-- processed/
|-- outputs/
|   `-- ML_Projet_Churn.pptx
|-- reports/
|   |-- figures/
|   |-- tables/
|   |-- churn_metrics.json
|   |-- logistic_regression_metrics.json
|   `-- knn_metrics.json
|-- src/
|   |-- load_churn.py
|   |-- 01_clean_churn.py
|   |-- 02_eda_churn.py
|   |-- 03_model_churn.py
|   |-- 04_logistic_regression_churn.py
|   `-- 05_knn_churn.py
`-- README.md
```

## How to Run

From the project root:

```powershell
python .\src\load_churn.py
python .\src\01_clean_churn.py
python .\src\02_eda_churn.py
python .\src\03_model_churn.py
python .\src\04_logistic_regression_churn.py
python .\src\05_knn_churn.py
```

If needed, install dependencies first:

```powershell
pip install pandas matplotlib scikit-learn
```

## What Recruiters Can Learn From This Project

This repository demonstrates the ability to:

- structure a small but complete machine learning pipeline,
- clean and prepare mixed-type tabular data,
- compare multiple classification algorithms,
- choose evaluation metrics based on business context,
- interpret model behavior instead of only reporting scores,
- and communicate technical results clearly through visuals and presentation material.

## Limitations and Next Steps

This project focuses on model comparison and interpretation rather than production deployment. A stronger next version could include:

- additional feature engineering,
- threshold tuning based on business cost,
- more advanced ensemble models,
- class-imbalance handling experiments,
- and model persistence for reuse on new data.
