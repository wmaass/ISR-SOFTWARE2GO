# CSV Analyzer — Tiny Synthesis Experiment

## Purpose

Build a small CSV data analyzer (~200-500 LOC) as a quick token-measurement baseline.

## Requirements

Build a working CSV analyzer with three modules in a `src/` directory.

### Module 1: Data Generator (`src/data_generator.py`)
- Generate a synthetic CSV of 500 sales records with columns: date, product, region, quantity, unit_price, customer_id
- Realistic distributions (5 products, 4 regions, dates spanning 12 months)
- Save to `output/sales_data.csv`
- Provide `generate_data() -> pd.DataFrame`

### Module 2: Analyzer (`src/analyzer.py`)
- Load CSV and compute: total revenue, revenue by product, revenue by region, monthly trend, top 10 customers
- Detect the best and worst performing product-region combinations
- Provide `analyze(df: pd.DataFrame) -> dict` returning all metrics

### Module 3: Report (`src/report.py`)
- Generate a bar chart of revenue by product (save as `output/revenue_by_product.png`)
- Generate a line chart of monthly revenue trend (save as `output/monthly_trend.png`)
- Write a text summary to `output/report.txt`
- Provide `generate_report(metrics: dict, df: pd.DataFrame)`

### Pipeline (`src/pipeline.py`)
- Wire all modules: generate -> analyze -> report
- Print execution time
- Runnable as: `python -m src.pipeline`

### Tests (`tests/test_all.py`)
- Test data generator produces correct schema and row count
- Test analyzer returns expected keys
- Test pipeline runs end-to-end and produces output files
- Runnable as: `python -m pytest tests/ -v`

### Project files
- `requirements.txt` (pandas, matplotlib, pytest only)
- `src/__init__.py`
- `tests/__init__.py`

## Constraints
- Python 3.10+, only pandas + matplotlib + pytest
- No external data — all synthetic
- All code must run without errors
- Target: ~200-500 LOC total including tests
