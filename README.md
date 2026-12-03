# Credit Card Fraud Detection

This project explores credit-card transactions and compares Logistic Regression
and Random Forest models for identifying fraudulent transactions in a highly
imbalanced dataset.

## Project structure

```text
data/             Source dataset
notebooks/        Data exploration, preprocessing, model training, comparison
results/          Model metrics and feature-importance CSV files
visualizations/   Exported charts
README.md         Project overview and run instructions
requirements.txt  Python dependencies
.gitignore        Generated and local-only files to exclude from Git
```

## Setup

Use Python 3.9 or later. From the project root, create and activate a virtual
environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the ULB Credit Card Fraud Detection dataset from Kaggle and place `creditcard.csv` in `data/`. The large dataset and archive are excluded from Git; do not commit them.

## Run the notebooks

Start Jupyter from the `notebooks/` directory so the notebooks' relative
`../data` and `../results` paths resolve to the project folders:

```bash
cd notebooks
jupyter lab
```

The preprocessing and modeling notebooks remove exact duplicate rows before making the same stratified 70/15/15 train/validation/test split. Scaling and SMOTE are fitted on training data only. Thresholds are selected on validation F1; test data is reserved for final evaluation. Fit times are recorded for comparison.

Run the notebooks in order:

1. `00_dataset_understanding.ipynb`
2. `01_exploratory_data_analysis.ipynb`
3. `02_preprocessing.ipynb`
4. `03_logistic_regression.ipynb`
5. `04_random_forest.ipynb`
6. `05_model_comparison.ipynb`

The model notebooks save their metrics to `results/`. The comparison notebook
uses those files to create the combined model-comparison CSVs. The current
exported charts are `visualizations/model_metrics_comparison.png` and
`visualizations/random_forest_feature_importance.png`; the summary report is
`report/final_report.pdf`.

## Evaluation

The notebooks compare precision, recall, F1-score, Average Precision (PR-AUC),
and ROC-AUC. Because fraud is rare, accuracy alone is not a useful measure of
model quality; consider the cost of missed fraud and false alarms when selecting
a model and decision threshold.
