# Titanic Logistic Regression Evaluation

This project evaluates the saved Logistic Regression model using held-out Titanic test data. It generates an ROC curve, calculates AUC, and writes the evaluation metrics to a Markdown report.

## Project files

- `model.pkl`: Previously trained Logistic Regression pipeline.
- `test_data.csv`: Held-out test rows used to evaluate the saved model.
- `evaluate_model.py`: Loads the model and test data, calculates metrics, saves `roc.png`, and creates `results.md`.
- `processed_titanic.csv`: Processed dataset used by the original training project.
- `train_model.py`: Original model training script.
- `roc.png`: Generated ROC curve.
- `results.md`: Generated evaluation report.

## Install dependencies

```bash
pip install -r requirements.txt
```

## Run evaluation

Keep all project files in the same folder, then run:

```bash
python evaluate_model.py
```

The script creates or overwrites `roc.png` and `results.md`.

## Metrics included

- Accuracy
- ROC AUC
- Confusion matrix
- Precision, recall, F1-score, and support for each class
