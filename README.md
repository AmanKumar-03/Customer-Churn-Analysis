# Customer Churn Analysis & Prediction

An end-to-end Machine Learning project for analyzing customer churn patterns and predicting customers who are likely to leave a telecommunications service.

## Project Overview

Customer churn is a major challenge for telecommunications companies. This project uses data analysis and machine learning to identify potential churn customers and support data-driven customer retention strategies.

### Objectives

- Analyze customer churn patterns using Exploratory Data Analysis.
- Clean and preprocess customer data.
- Perform feature engineering.
- Train a Random Forest classification model.
- Evaluate model performance using multiple metrics.
- Optimize the classification threshold using training Out-of-Fold predictions.
- Build an interactive Streamlit application for churn prediction.

## Dataset

**Dataset:** IBM Telco Customer Churn

- Original records: 7,043
- Original features: 21
- Target column: `Churn`
- Customer identifier: `customerID`
- Binary target: `Churn_Binary`

The dataset includes customer demographics, subscribed services, contract information, billing details and churn status.

**Note:** Raw and processed customer datasets are excluded from this repository. Place the original dataset at `data/raw/Customer-Churn.csv` before running the pipeline.

## Technology Stack

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Git and GitHub

## Project Structure

```text
Customer-Churn-Analysis/
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
│
├── models/
│   ├── model_metadata.json
│   └── random_forest_pipeline.joblib
│
├── reports/
│   ├── eda/
│   └── model_evaluation/
│
├── src/
│   ├── data/
│   │   ├── data_preprocessing.py
│   │   └── data_split.py
│   │
│   ├── features/
│   │   └── feature_engineering.py
│   │
│   ├── models/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── predict.py
│   │
│   ├── visualization/
│   │   └── eda.py
│   │
│   ├── config.py
│   └── __init__.py
│
├── app.py
├── main.py
├── requirements.txt
└── README.md
```

## Machine Learning Workflow

### 1. Data Cleaning and Preprocessing

- Handle missing and invalid values.
- Convert columns into appropriate data types.
- Validate customer records.
- Prepare the dataset for analysis and modeling.

### 2. Exploratory Data Analysis

EDA explores customer churn patterns through:

- Churn distribution.
- Customer tenure analysis.
- Monthly and total charges.
- Contract type and churn.
- Internet service and churn.
- Payment methods and churn.
- Correlation analysis.

EDA charts and summaries are stored in `reports/eda/`.

### 3. Feature Engineering

The project creates additional features to capture customer behavior and potential churn risk.

Examples:

- `TenureGroup`
- `ContractRisk`
- `TotalServices`
- `ProtectionServiceCount`
- `PaymentRisk`
- `MonthlyChargePerService`
- `IsNewCustomer`
- `FiberMonthToMonth`
- `HasAutomaticPayment`

### 4. Data Splitting

A stratified train-test split is used.

| Parameter | Value |
|---|---:|
| Training data | 80% |
| Testing data | 20% |
| Training records | 5,634 |
| Testing records | 1,409 |
| Random state | 42 |
| Cross-validation folds | 5 |

### 5. Model Training

**Selected model: Random Forest Classifier**

Saved model: `models/random_forest_pipeline.joblib`

| Hyperparameter | Value |
|---|---:|
| n_estimators | 800 |
| max_depth | 15 |
| min_samples_split | 5 |
| min_samples_leaf | 10 |
| max_features | 0.4 |
| max_samples | 0.65 |
| random_state | 42 |

Class weights: `{0: 1, 1: 1.5}`

### 6. Threshold Optimization

The classification threshold is selected using training Out-of-Fold (OOF) predictions rather than tuning against the test set.

The threshold selection prioritizes recall, followed by F1-score and a higher threshold as tie-breakers.

**Selected threshold: 0.47**

## Model Performance

The following metrics represent the saved model's training Out-of-Fold evaluation.

| Metric | OOF Score |
|---|---:|
| Accuracy | 79.59% |
| Precision | 60.63% |
| Recall | 65.82% |
| F1-score | 63.12% |
| ROC-AUC | 84.59% |
| Average Precision | 66.17% |

**Note:** These are OOF training results, not final test-set performance.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/AmanKumar-03/Customer-Churn-Analysis.git
cd Customer-Churn-Analysis
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Place `Customer-Churn.csv` inside:

```text
data/raw/Customer-Churn.csv
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

## Documentation

This project uses [MkDocs](https://www.mkdocs.org/) for documentation.

Build documentation locally:

```bash
mkdocs build
```

Serve documentation locally:

```bash
mkdocs serve
```

## Future Improvements

- Compare Random Forest, XGBoost and CatBoost.
- Improve churn recall while maintaining acceptable precision.
- Add model explainability using SHAP.
- Improve the Streamlit dashboard.
- Develop customer retention recommendations.
- Deploy the application.

## Author

**Aman Kumar**

B.Tech – Computer Science and Engineering  
Specialization: Data Science

GitHub: [AmanKumar-03](https://github.com/AmanKumar-03)

---

If you find this project useful, consider giving the repository a ⭐.

**GitHub Repository:** [Customer-Churn-Analysis](https://github.com/AmanKumar-03/Customer-Churn-Analysis)