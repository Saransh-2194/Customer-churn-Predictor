# Customer Churn Prediction

This project trains a bagging ensemble of decision trees to predict customer churn from the Telco dataset. It also includes a Streamlit app for interactive analysis and prediction.

## Setup

```bash
python -m venv salesenv
./salesenv/Scripts/Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train the model

```bash
python train.py
```

This generates:
- model.pkl
- results.json
- feature_names.json
- preprocessed_data.npz
- telco_encoded.csv

## Run the app

```bash
streamlit run app.py
```

## Project structure

- train.py: trains the baseline tree and bagging ensemble
- preprocessing.py: loads and encodes the dataset, with caching
- app.py: Streamlit dashboard and interactive predictor
- evaluation.py: metrics and ROC curve utilities
- bagging.py, decision_tree.py: from-scratch models

## Notes

- Update config.py if you move or rename the dataset.
- If you change the raw CSV, rerun train.py to refresh cached data.
