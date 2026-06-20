import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.algorithms import QSVC
from qiskit.primitives import Sampler

# -----------------------------
# 1. Load dataset
# -----------------------------
df = pd.read_excel(r"C:\Users\tiya2\OneDrive\Documents\AI_DA\Crop_recommendation.xlsx")

X = df.drop(columns=["label"])
y = df["label"]

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Scale numeric features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# -----------------------------
# 2. Quantum Feature Map
# -----------------------------
feature_map = ZZFeatureMap(feature_dimension=X_train.shape[1], reps=2, entanglement="linear")

# -----------------------------
# 3. QSVC (Quantum SVM Classifier)
# -----------------------------
sampler = Sampler()  # backend
qsvc = QSVC(quantum_kernel=None, feature_map=feature_map, quantum_instance=sampler)

# Train QSVC
qsvc.fit(X_train, y_train)

# -----------------------------
# 4. Predictions & Evaluation
# -----------------------------
y_pred = qsvc.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Test Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# Sample predictions
print("\nSample predictions:")
for true, pred in zip(y_test[:10], y_pred[:10]):
    print(f"True: {label_encoder.inverse_transform([true])[0]} | Pred: {label_encoder.inverse_transform([pred])[0]}")
