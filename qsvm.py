import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import os


# ---------------- Quantum Feature Map ----------------
def feature_map_circuit(x: np.ndarray) -> QuantumCircuit:
    n = len(x)
    qc = QuantumCircuit(n)

    # Encode features as rotations
    for i, xi in enumerate(x):
        qc.ry(xi, i)

    # Add entanglement (CZ between neighbors)
    if n > 1:
        for i in range(n - 1):
            qc.cz(i, i + 1)

    return qc


def statevector_from_features(x: np.ndarray) -> np.ndarray:
    qc = feature_map_circuit(x)
    sv = Statevector.from_instruction(qc)
    return np.array(sv.data, dtype=complex)


# ---------------- Quantum Kernel ----------------
def quantum_fidelity_kernel(X: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    svecs = [statevector_from_features(X[i]) for i in range(n)]

    K = np.empty((n, n), dtype=float)
    for i in range(n):
        for j in range(i, n):
            ov = np.vdot(svecs[i], svecs[j])  # inner product
            fid = np.abs(ov) ** 2             # fidelity
            K[i, j] = fid
            K[j, i] = fid
    return K


# ---------------- Main Demo ----------------
def demo_with_dataset():
    # Check current folder
    print("Current working dir:", os.getcwd())
    print("Files in folder:", os.listdir())

    # Load dataset (make sure data_core_qsvm.csv is in the SAME folder as qsvm.py)
    df = pd.read_csv("data_core_qsvm.csv")

    # Select numerical features
    X = df[["Temparature", "Humidity", "Moisture", "Nitrogen", "Potassium", "Phosphorous"]].values

    # Encode labels (Fertilizer Name)
    le = LabelEncoder()
    y = le.fit_transform(df["Fertilizer Name"])

    # Scale features into [0, π] for quantum rotation angles
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    X = scaler.fit_transform(X)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Compute kernel for training
    K_train = quantum_fidelity_kernel(X_train)

    # Precompute statevectors for efficiency
    svecs_train = [statevector_from_features(x) for x in X_train]
    svecs_test = [statevector_from_features(x) for x in X_test]

    # Compute kernel for testing
    K_test = np.empty((len(X_test), len(X_train)), dtype=float)
    for i, svt in enumerate(svecs_test):
        for j, svtr in enumerate(svecs_train):
            ov = np.vdot(svt, svtr)
            K_test[i, j] = np.abs(ov) ** 2

    # Train SVM with quantum kernel
    clf = SVC(kernel="precomputed", C=1.0)
    clf.fit(K_train, y_train)

    # Predictions
    y_pred = clf.predict(K_test)
    acc = accuracy_score(y_test, y_pred)

    print("Test accuracy:", acc)
    print("Sample predictions:")
    for yt, yp in list(zip(y_test[:10], y_pred[:10])):
        print(f" True: {le.inverse_transform([yt])[0]} | Pred: {le.inverse_transform([yp])[0]}")


if __name__ == "__main__":
    demo_with_dataset()
