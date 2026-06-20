# Quantum Support Vector Machine (QSVM)

## Overview

This project implements a **Quantum Support Vector Machine (QSVM)**, a quantum-enhanced machine learning algorithm that leverages quantum computing principles for classification tasks. The model uses quantum feature maps to encode classical data into quantum states and applies support vector machine techniques in a quantum feature space.

The objective of this project is to explore how quantum computing can improve machine learning performance and provide insights into quantum-enhanced classification methods.

---

## Features

* Quantum feature mapping for data encoding
* Binary classification using Quantum Support Vector Machine
* Data preprocessing and feature scaling
* Model training and evaluation
* Performance comparison with classical approaches
* Visualization of classification results and accuracy metrics

---

## Technologies Used

* Python
* Qiskit
* NumPy
* Pandas
* Scikit-learn
* Matplotlib

---

## Installation

1. Clone the repository

```bash
git clone https://github.com/your-username/qsvm-project.git
cd qsvm-project
```

2. Create a virtual environment

```bash
python -m venv venv
```

3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

Linux/Mac:

```bash
source venv/bin/activate
```

4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

Run the QSVM model:

```bash
python src/qsvm_model.py
```

Train and evaluate the model:

```bash
python src/evaluation.py
```

---

## Methodology

1. Load and preprocess the dataset.
2. Normalize features for efficient quantum encoding.
3. Encode classical data using a quantum feature map.
4. Construct the quantum kernel matrix.
5. Train the Quantum Support Vector Machine.
6. Evaluate classification performance using metrics such as:

   * Accuracy
   * Precision
   * Recall
   * F1 Score

---

## Results

The QSVM model demonstrates the application of quantum computing concepts to machine learning classification problems. Performance metrics and visualizations are generated to assess model effectiveness and compare results with traditional machine learning approaches.

---

## Future Enhancements

* Multi-class classification support
* Hybrid quantum-classical optimization
* Deployment as a web application
* Testing on larger real-world datasets
* Comparison with advanced classical SVM kernels

---

## Learning Outcomes

Through this project, I gained practical experience in:

* Quantum Machine Learning
* Quantum Computing Fundamentals
* Qiskit Framework
* Classification Algorithms
* Data Preprocessing and Evaluation
* Hybrid Quantum-Classical Systems


Feel free to contribute, raise issues, or suggest improvements.
