# Churn Analysis Pipeline — Synthesis Experiment

## Purpose

You are building a **production-quality customer churn analysis pipeline** from scratch. This is an empirical experiment to measure the actual token consumption and time required for AI-driven software synthesis of a "small system" (~3K LOC, 5 sub-modules).

## Requirements

Build a complete, working churn analysis system with the following **five sub-modules**. Each must be a separate Python module in a `src/` directory, independently testable.

### Module 1: Data Connector (`src/data_connector.py`)
- Generate a realistic synthetic churn dataset (no external downloads): ~10,000 customers with 15-20 features (tenure, monthly charges, contract type, internet service, payment method, tech support calls, etc.)
- Include realistic correlations (e.g., month-to-month contracts churn more)
- Provide a clean `load_data() -> pd.DataFrame` interface
- Include data validation (schema checks, missing value report)

### Module 2: Feature Engineering (`src/feature_engineering.py`)
- Encode categorical variables (one-hot or target encoding)
- Create derived features: tenure buckets, charge-to-tenure ratio, service count, interaction terms
- Handle missing values with documented strategy
- Feature scaling (StandardScaler)
- Provide `engineer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]` returning features and feature names

### Module 3: ML Model (`src/model.py`)
- Train/test split (80/20, stratified)
- Train three models: Logistic Regression, Random Forest, XGBoost (or Gradient Boosting if XGBoost unavailable)
- Hyperparameter tuning via cross-validation for the best model
- Compute metrics: accuracy, precision, recall, F1, AUC-ROC
- Feature importance extraction
- Provide `train_and_evaluate(X, y) -> dict` returning metrics, best model, feature importances

### Module 4: Visualization & Report (`src/visualization.py`)
- Confusion matrix heatmap
- ROC curves for all three models
- Feature importance bar chart (top 15)
- Churn rate by key segments (contract type, tenure bucket)
- Save all plots as PNG files in `output/`
- Generate a text summary report (`output/report.txt`) with key findings

### Module 5: Pipeline Orchestrator (`src/pipeline.py`)
- Wire all modules together: load -> engineer -> train -> visualize
- End-to-end error handling
- Logging with timestamps
- Print total execution time
- Runnable as: `python -m src.pipeline`

### Tests (`tests/`)
- At least one test per module (5+ test files)
- Test data connector produces valid schema
- Test feature engineering handles edge cases
- Test model achieves AUC > 0.70 on synthetic data
- Test visualization produces output files
- Test full pipeline runs end-to-end
- Runnable as: `python -m pytest tests/ -v`

### Project Files
- `requirements.txt` with all dependencies
- `src/__init__.py`
- `tests/__init__.py`

## Constraints

- Python 3.10+
- Use only: pandas, numpy, scikit-learn, matplotlib, seaborn, xgboost (optional), pytest
- No external data downloads — all data is synthetic
- All code must run without errors
- Total system should be ~2,000-4,000 LOC including tests

## Deliverables

After building all modules:
1. Run `python -m pytest tests/ -v` and ensure all tests pass
2. Run `python -m src.pipeline` and ensure it completes successfully and produces output files
3. Count total lines of code: `find src tests -name "*.py" | xargs wc -l`

## Important

Build each module fully before moving to the next. Do not stub out or skip functionality. This is meant to be a complete, working system.
