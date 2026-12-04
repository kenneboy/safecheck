# SafeCheck CUNY

AI scam checker for CUNY students, backed by NYC Open Data fraud analysis.

## Setup (5 min)
```
pip install -r requirements.txt
```
Put these in `data/`:
- `nypd_fraud.csv` (NYPD complaints, fraud filter)
- `dcwp_complaints.csv` (DCWP Consumer Complaints)
- `broadband_zip.csv` (Broadband Adoption by Zip Code)
- `SMSSpamCollection` (unzipped from UCI)
- `cuny_scam_examples.csv` (already included)

## Run in this order
1. `python analysis.py` → charts, heat map, `outputs/key_findings.txt`, `outputs/priority_zips.csv`
2. `python train_model.py` → `model.joblib`, `outputs/model_report.txt`
3. `streamlit run app.py` → demo opens in the browser

## Files
- `analysis.py`: trends, borough and type breakdowns, victim age, heat map, ZIP join with broadband, priority ZIPs
- `train_model.py`: TF-IDF (words + characters) + logistic regression, with a test-set report and a CUNY-only cross-validation report
- `app.py`: paste a message → risk score + red flags + next steps, with a data tab. Nothing is stored.

## Improve the model fast
Add more rows to `data/cuny_scam_examples.csv` (real scams teammates received, with personal info removed) and rerun `train_model.py`.
