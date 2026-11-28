# Titanic Logistic Regression: Evaluation Results

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 0.8045 (80.45%) |
| ROC AUC | 0.8411 |

## Confusion Matrix

Rows represent actual classes and columns represent predicted classes.

| Actual / Predicted | Not Survived (0) | Survived (1) |
|---|---:|---:|
| Not Survived (0) | 97 | 13 |
| Survived (1) | 22 | 47 |

## Classification Report

```text
              precision    recall  f1-score   support

           0     0.8151    0.8818    0.8472       110
           1     0.7833    0.6812    0.7287        69

    accuracy                         0.8045       179
   macro avg     0.7992    0.7815    0.7879       179
weighted avg     0.8029    0.8045    0.8015       179
```

## ROC Curve

![ROC Curve](roc.png)
