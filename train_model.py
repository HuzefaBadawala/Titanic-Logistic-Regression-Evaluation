from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Load processed Titanic data
data_file = Path("processed_titanic.csv")
if not data_file.exists():
    raise FileNotFoundError("Keep processed_titanic.csv beside this script.")

df = pd.read_csv(data_file)

# Split the dataset into features (X) and target (y)
y = df["Survived"]
X = df.drop(columns=["Survived"])

# Use numeric columns only. Remaining text columns such as Name,
# Ticket and Cabin are not suitable as direct Logistic Regression inputs.
X = X.select_dtypes(include="number")

# Split into 80% training and 20% testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Create and train the Logistic Regression pipeline
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)
model.fit(X_train, y_train)

# Evaluate test accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

# Save the fitted model with joblib
joblib.dump(model, "model.pkl")
print("Trained model saved as model.pkl")
