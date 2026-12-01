import os

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


# Step 1
iris = load_iris()
X = iris.data
y = iris.target

print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])
print("Feature names:", iris.feature_names)
print("Class names:", iris.target_names.tolist())
print()

# Step 2
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training samples:", len(X_train))
print("Test samples:", len(X_test))
print()

# Step 3
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Step 4
y_pred = model.predict(X_test)

print("Actual vs Predicted (first 10):")
for actual, predicted in zip(y_test[:10], y_pred[:10]):
    actual_name = iris.target_names[actual]
    predicted_name = iris.target_names[predicted]
    print(f"  {actual_name:<12} -> {predicted_name}")
print()

# Step 5
accuracy = accuracy_score(y_test, y_pred)
print("Test Accuracy:", accuracy)

matrix = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(matrix)

correct = matrix.trace()
incorrect = matrix.sum() - correct
print("Correct predictions:", correct)
print("Incorrect predictions:", incorrect)
print()

# Step 6
joblib.dump(model, "model.joblib")

if os.path.exists("model.joblib"):
    print("Model saved to model.joblib")
print()

# Step 7
loaded_model = joblib.load("model.joblib")
loaded_pred = loaded_model.predict(X_test)
loaded_accuracy = accuracy_score(y_test, loaded_pred)

print("Original model accuracy:", accuracy)
print("Loaded model accuracy:", loaded_accuracy)

if accuracy == loaded_accuracy:
    print("The loaded model gives the same result.")
else:
    print("The results are different.")
