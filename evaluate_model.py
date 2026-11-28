from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

# Load the saved model and held-out test data.
model_path = Path("model.pkl")
test_path = Path("test_data.csv")

if not model_path.exists():
    raise FileNotFoundError("model.pkl not found. Keep it beside this script.")
if not test_path.exists():
    raise FileNotFoundError("test_data.csv not found. Keep it beside this script.")

model = joblib.load(model_path)
test_df = pd.read_csv(test_path)

if "Survived" not in test_df.columns:
    raise ValueError("test_data.csv must contain the 'Survived' target column.")

y_test = test_df["Survived"]
X_test = test_df.drop(columns=["Survived"])

# Generate class predictions and survival probabilities.
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Calculate evaluation metrics.
accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, digits=4)

# Plot and save the ROC curve.
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"Logistic Regression (AUC = {auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Titanic Survival Prediction")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("roc.png", dpi=300)
plt.close()

# Write all requested metrics to a Markdown report.
results = f"""# Titanic Logistic Regression: Evaluation Results

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | {accuracy:.4f} ({accuracy * 100:.2f}%) |
| ROC AUC | {auc:.4f} |

## Confusion Matrix

Rows represent actual classes and columns represent predicted classes.

| Actual / Predicted | Not Survived (0) | Survived (1) |
|---|---:|---:|
| Not Survived (0) | {cm[0, 0]} | {cm[0, 1]} |
| Survived (1) | {cm[1, 0]} | {cm[1, 1]} |

## Classification Report

```text
{report.rstrip()}
```

## ROC Curve

![ROC Curve](roc.png)
"""

Path("results.md").write_text(results, encoding="utf-8")

print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"ROC AUC: {auc:.4f}")
print("Confusion matrix:")
print(cm)
print("Classification report:")
print(report)
print("Saved ROC plot as roc.png")
print("Saved metrics summary as results.md")
