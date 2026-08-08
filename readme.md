# Freight Rate Prediction

## Run

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the scorer:

```bash
python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv
```

## Files

- `validation_predictions.csv` must contain `load_id,predicted_rate` for all validation rows.
- `december-chart-inputs.csv` must contain the completed December predictions.
- The scorer creates `scorer_results/candidate_december.png`.
