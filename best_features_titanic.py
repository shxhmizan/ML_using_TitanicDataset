# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

# Load dataset
titanic = pd.read_csv("Titanic-Dataset.csv")

# =========================
# DATA PREPROCESSING
# =========================
titanic.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1, inplace=True)

titanic['Age'] = titanic['Age'].fillna(titanic['Age'].median())
titanic['Embarked'] = titanic['Embarked'].fillna(titanic['Embarked'].mode()[0])

# Encode categorical variables
label_encoders = {}
for column in ['Sex', 'Embarked']:
    le = LabelEncoder()
    titanic[column] = le.fit_transform(titanic[column])
    label_encoders[column] = le

# Features & target
X = titanic.drop('Survived', axis=1)
y = titanic['Survived']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling (for SVM)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# MODEL TRAINING
# =========================
models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC(kernel='linear', random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

results = {}

for name, model in models.items():
    if name == "SVM":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred,
        target_names=['Not Survived', 'Survived'],
        output_dict=True
    )
    confusion = confusion_matrix(y_test, y_pred)

    results[name] = {
        "Accuracy": accuracy,
        "F1": report["weighted avg"]["f1-score"],
        "Confusion Matrix": confusion
    }

# Show results
summary_df = pd.DataFrame(results).T
print("\n=== Model Comparison ===")
print(summary_df[['Accuracy', 'F1']])

# =========================
# VISUALIZATION
# =========================
model_names = list(results.keys())
accuracies = [results[m]["Accuracy"] for m in model_names]
f1_scores = [results[m]["F1"] for m in model_names]

bar_width = 0.35
index = np.arange(len(model_names))

plt.figure(figsize=(10, 6))
plt.bar(index, accuracies, bar_width, label='Accuracy')
plt.bar(index + bar_width, f1_scores, bar_width, label='F1-score')

plt.xlabel('Models')
plt.ylabel('Scores')
plt.title('Model Performance Comparison')
plt.xticks(index + bar_width / 2, model_names, rotation=45)
plt.legend()
plt.tight_layout()
plt.show()

# =========================
# RANDOM FOREST FEATURE IMPORTANCE
# =========================
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

importances = rf_model.feature_importances_
feature_names = X.columns

feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

print("\n=== Feature Importance Ranking ===")
print(feature_importance_df)

# Plot feature importance
plt.figure(figsize=(8, 5))
plt.barh(feature_importance_df['Feature'], feature_importance_df['Importance'])
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Feature Importance - Random Forest")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# =========================
# TOP FEATURE SELECTION
# =========================
top_n = 5  # You can change this
top_features = feature_importance_df.head(top_n)['Feature']

print("\nTop Features:", list(top_features))

X_top = X[top_features]

# Split again using top features
X_train_top, X_test_top, y_train_top, y_test_top = train_test_split(
    X_top, y, test_size=0.2, random_state=42
)

# Train model using top features
rf_model.fit(X_train_top, y_train_top)
y_pred_top = rf_model.predict(X_test_top)

top_accuracy = accuracy_score(y_test_top, y_pred_top)

print("\nAccuracy using Top Features:", top_accuracy)