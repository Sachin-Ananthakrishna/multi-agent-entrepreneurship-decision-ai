# A Multi-Agent Artificial Intelligence Framework for Entrepreneurial Decision Support and Probabilistic Business Risk Assessment

An integrated multi-agent AI system combining prediction, risk assessment, and strategic planning to support entrepreneurial decision-making and business feasibility analysis.

## Prediction Agent (Random Forest)

This repository now includes a Prediction Agent that performs:

- Revenue prediction using `RandomForestRegressor`
- Success classification using `RandomForestClassifier`

Main dataset used:

- `datasets/restaurant_data.csv`

### Features

- Seating Capacity
- Average Meal Price
- Expected Footfall
- Estimated Revenue Proxy
- Occupancy Rate
- Peak Load Factor
- Location Category (derived from city mapping)
- Cuisine

Targets:

- Regression target: `Revenue`
- Classification target: `Success = 1 if Revenue > median(Revenue) and Expected Footfall > median(Expected Footfall) else 0`

Notes:

- Expected Footfall is estimated from reservation and popularity signals in the training data.
- Revenue sensitivity is stabilized using footfall-based sensitivity smoothing in the dashboard.
- User-provided city names are mapped internally to `Rural`, `Downtown`, or `Suburban`.

## Project Structure

```
datasets/
	enhanced_zomato_dataset_clean.csv
	indian_restaurants.csv
	restaurant_data.csv

src/
	data_preprocessing.py
	feature_engineering.py
	train_regression.py
	train_classification.py
	evaluate.py
	utils.py

models/
	revenue_model.pkl
	success_model.pkl

notebooks/
	exploration.ipynb

outputs/
	metrics.txt
	feature_importance.png

app.py
requirements.txt
README.md
```

## Setup

1. Install dependencies:

	 ```bash
	 pip install -r requirements.txt
	 ```

2. Train regression model:

	 ```bash
	 python src/train_regression.py
	 ```

3. Train classification model:

	 ```bash
	 python src/train_classification.py
	 ```

4. Run app:

	 ```bash
	 streamlit run app.py
	 ```

5. Run automated sanity tests:

	 ```bash
	 python src/sanity_test.py --num-scenarios 20
	 ```

## Outputs

After training, the following artifacts are generated:

- `models/revenue_model.pkl`
- `models/success_model.pkl`
- `outputs/metrics.txt`
- `outputs/feature_importance.png`
- `outputs/sensitivity_analysis.png`
- `outputs/sensitivity_analysis.csv`
- `outputs/processed_regression.npz`
- `outputs/processed_classification.npz`
- `outputs/feature_order_regression.txt`
- `outputs/feature_order_classification.txt`
- `outputs/classification_split_audit.txt`
- `outputs/footfall_importance.txt`
- `outputs/model_comparison.txt`

## Sanity Test Output

`src/sanity_test.py` evaluates each random scenario in two modes:

- Raw model output (`Raw_*` columns)
- System-adjusted output (`Revenue_*`, `Success_*` columns)

The CSV report includes pass/fail for both, and the final `Pass/Fail` column reflects
system-adjusted behavior used by the dashboard.
