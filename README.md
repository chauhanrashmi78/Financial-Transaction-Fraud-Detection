# Financial Transaction Fraud Detection

A Machine Learning project to detect suspicious and fraudulent financial transactions using anomaly detection techniques.

## Project Overview

Financial fraud is a major challenge in digital transactions. This project uses Machine Learning models to identify unusual transaction patterns and help detect potentially fraudulent activities.

## Objectives

- Detect suspicious financial transactions.
- Identify unusual transaction patterns.
- Calculate a fraud score.
- Compare anomaly detection models.
- Display prediction results through an interactive dashboard.

## Machine Learning Models

- **Isolation Forest** – Detects unusual transaction patterns.
- **Local Outlier Factor (LOF)** – Identifies transactions that differ from their nearby data points.
- **One-Class SVM – Detects abnormal transactions by learning the boundary of normal transaction patterns.

## Project Features

- Transaction input and fraud detection.
- Anomaly detection using Machine Learning.
- Fraud score calculation.
- Model comparison.
- Interactive Streamlit dashboard.
- Transaction risk analysis.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Joblib
- Jupyter Notebook

## Project Structure

```text
Financial-Transaction-Fraud-Detection/
│
├── app.py
├── requirements.txt
│
├── models/
│   ├── isolation_forest.pkl
│   ├── lof_model.pkl
│   ├── one_class_svm.pkl
│   └── preprocessor.pkl
│
└── notebook/
    └── Financial_Transaction_Fraud_Detection_.ipynb
```

## Installation and Usage

**1. Clone the repository**

```bash
git clone https://github.com/chauhanrashmi78/Financial-Transaction-Fraud-Detection.git
```

**2. Open the project folder**

```bash
cd Financial-Transaction-Fraud-Detection
```

**3. Install the required libraries**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

## Dataset

This project uses the PaySim financial transaction dataset for transaction analysis and fraud detection.

## Project Outcome

The project provides an interactive dashboard to analyze transactions, identify suspicious activities, and display fraud detection results using Machine Learning.

## Author

**Rashmi Chauhan**



---

