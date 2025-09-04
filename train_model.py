# sleep_apnea_model.py

import pandas as pd
import numpy as np
import joblib
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# 1. Load dataset
df = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")

print("Dataset shape:", df.shape)
print(df.head())

# 2. Preprocessing
# Encode categorical variables
categorical_cols = df.select_dtypes(include=['object']).columns
encoder = LabelEncoder()
for col in categorical_cols:
    df[col] = encoder.fit_transform(df[col])

# Features & target
X = df.drop("Sleep Disorder", axis=1)  # Assuming 'Sleep Disorder' is the target
y = df["Sleep Disorder"]

# Scale numerical features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Train Random Forest
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluation
y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average="weighted"))
print("Recall:", recall_score(y_test, y_pred, average="weighted"))
print("F1-score:", f1_score(y_test, y_pred, average="weighted"))

# 5. Save model
joblib.dump(model, "sleep_apnea_rf_model.pkl")
# Get feature names
feature_names = df.drop("Sleep Disorder", axis=1).columns.tolist()

joblib.dump(feature_names, "feature_names.pkl")
print("✅ Model saved as sleep_apnea_rf_model.pkl")

# 6. SHAP explanations
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Summary plot
shap.summary_plot(shap_values, X_test, feature_names=X.columns)
plt.savefig("shap_summary.png")
print("✅ SHAP summary plot saved as shap_summary.png")

# 7. LIME explanations
lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=np.array(X_train),
    feature_names=X.columns,
    class_names=np.unique(y).astype(str),
    mode='classification'
)

i = 5  # explain the 5th test instance
exp = lime_explainer.explain_instance(
    X_test[i], model.predict_proba, num_features=10
)
exp.save_to_file("lime_example.html")
print("✅ LIME explanation saved as lime_example.html")
