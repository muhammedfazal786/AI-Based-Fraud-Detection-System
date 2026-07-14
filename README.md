# 🛡️ AI-Based Fraud Detection System for E-Commerce

## 📌 Overview

The AI-Based Fraud Detection System is a machine learning project developed to identify fraudulent e-commerce transactions. The system analyzes customer, product, payment, and shipping information to predict whether a transaction is **Normal** or **Fraudulent**.

The project follows a complete Data Science workflow including data preprocessing, feature engineering, model building, hyperparameter tuning, evaluation, and deployment using **Streamlit**.

---

## 🎯 Objectives

- Detect fraudulent e-commerce transactions.
- Improve transaction security using machine learning.
- Reduce financial losses caused by fraud.
- Build a scalable fraud prediction system.

---

## 📂 Dataset

**Dataset:** Olist Brazilian E-Commerce Dataset

The dataset contains over **100,000+** e-commerce transactions including:

- Customer Information
- Seller Information
- Product Information
- Payment Details
- Shipping Details
- Order Information

Target Variable:

```
fraud_label
```

---

## ⚙️ Project Workflow

```
Dataset
     │
     ▼
Data Preparation
     │
     ▼
Feature Engineering
     │
     ▼
Model Building
     │
     ▼
Model Comparison
     │
     ▼
Hyperparameter Tuning
     │
     ▼
Model Evaluation
     │
     ▼
Streamlit Deployment
```

---

## 📁 Project Structure

```
AI-Based-Fraud-Detection-System/
│
├── data/
│   └── olist_combined_dataset.csv
│
├── models/
│   ├── fraud_model.pkl
│   ├── fraud_model_v1.pkl
│   ├── fraud_model_v2.pkl
│   ├── label_encoders.pkl
│   └── label_encoders_v1.pkl
│
├── 01_Data_Preparation.ipynb
├── 02_Feature_Engineering.ipynb
├── 03_Model_Building.ipynb
├── 04_Model_Evaluation.ipynb
├── 05_Model_Comparison.ipynb
├── 06_Hyperparameter_Tuning.ipynb
├── 07_Final_Model_Analysis.ipynb
│
├── app.py
├── requirements.txt
├── README.md
└── AI_Based_Fraud_Detection_Project_Documentation.pdf
```

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook

---

## 🧠 Feature Engineering

The following features were engineered to improve fraud detection:

- Order Hour
- Order Day of Week
- Weekend Indicator
- Freight Ratio
- Product Volume
- Fraud Score

These features help the model identify suspicious transaction patterns.

---

## 🤖 Machine Learning Model

After comparing multiple algorithms, the **Random Forest Classifier** was selected as the final model due to its superior performance.

Model optimization was performed using hyperparameter tuning to improve prediction accuracy and reduce overfitting.

---

## 📊 Model Performance

| Metric | Score |
|---------|-------|
| Accuracy | **99.24%** |
| Precision | **88.38%** |
| Recall | **86.16%** |
| F1-Score | **87.24%** |
| ROC-AUC | **0.9977** |

---

## 📈 Visualizations

The project includes:

- Fraud Label Distribution
- Fraud Score Distribution
- Correlation Heatmap
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- Feature Importance

---

## ⚠️ Project Limitation

The **fraud_score** feature was created using manually designed rules rather than learned directly from historical fraud behavior.

As a result, the model sometimes assigns higher importance to features such as **product volume** and **product weight**, which does not necessarily indicate fraud in every real-world scenario.

Future improvements should replace these manual rules with features learned automatically from real fraud datasets.

---

## 🚀 Future Enhancements

- Replace rule-based fraud scoring with learned fraud patterns.
- Train on real-world labeled fraud datasets.
- Implement real-time fraud detection.
- Deploy using FastAPI and Docker.
- Explore advanced models such as XGBoost, LightGBM, and Deep Learning.
- Continuous model retraining using new transaction data.

---

## ▶️ Running the Project

### Clone the repository

```bash
git clone https://github.com/your-username/AI-Based-Fraud-Detection-System.git
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Launch the Streamlit application

```bash
streamlit run app.py
```

---

## 📚 References

- Olist Brazilian E-Commerce Dataset
- Scikit-learn Documentation
- Python Documentation
- Pandas Documentation
- Streamlit Documentation
---

## 👨‍💻 Author

**Muhammed Fazal A**

AI & Data Science Intern

GitHub: https://github.com/muhammedfazal786

---

## 📄 License

This project is intended for educational and research purposes.