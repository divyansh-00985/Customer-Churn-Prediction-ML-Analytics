# 🔮 Explainable Customer Churn Engine

An end-to-end machine learning pipeline and interactive web application designed to predict telecom customer churn and explain individual risk drivers using **XGBoost** and **SHAP (Shapley Additive exPlanations)**.

---

## 📌 Business Problem
In subscription-based telecom services, acquiring a new customer costs significantly more than retaining an existing one. Unidentified churn leads to direct recurring revenue loss. The objective of this project is to:
1. Analyze historical subscriber behavior to uncover key drivers of churn.
2. Engineer domain-specific features using **SQL (DuckDB)** and **Python**.
3. Benchmark baseline statistical models against regularized gradient boosting, prioritizing **Recall** and **ROC-AUC** to maximize coverage of at-risk customers.
4. Provide transparent, individual-level explanations for predictions using Cooperative Game Theory (**SHAP**) via an interactive **Streamlit** dashboard.

---

## 📊 Key Exploratory & Modeling Insights
* **Class Imbalance:** Out of 7,043 customer records, **26.5%** churned while **73.5%** were retained.
* **Contract Commitment:** Month-to-month subscribers accounted for the vast majority of churn, whereas 1-year and 2-year contract holders showed high retention.
* **Top Churn Drivers (via SHAP):**
  1. **Tenure:** Newer customers (low tenure) carry the highest risk; retention stabilizes significantly after the first year.
  2. **Monthly Charges:** Higher recurring monthly bills strongly push customers toward churn.
  3. **Payment Method:** Customers paying via Electronic Check exhibit notably higher churn propensity than those on automated payment methods.

---

## 🏆 Model Performance Comparison

Models were evaluated on a stratified 80/20 train-test split using class weighting (`scale_pos_weight`) to handle dataset imbalance:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 72.68% | 0.4905 | 0.7567 | 0.5952 | 0.8162 |
| **Random Forest** | 75.94% | 0.5581 | 0.4492 | 0.4978 | 0.7823 |
| **XGBoost Classifier (Winner)** | **74.88%** | **0.5181** | **0.7647** | **0.6177** | **0.8212** |

---
## 🖥️ Application Preview

### 1. Real-Time Churn Risk Scoring
![Streamlit Dashboard](Images/dashboard.png)

### 2. Local Feature Interpretability (SHAP Waterfall)
![SHAP Waterfall Plot](Images/shap_waterfall.png)

--

## 🛠️ Tech Stack
* **Data Manipulation & SQL:** Python, Pandas, NumPy, DuckDB
* **Machine Learning & Explainability:** Scikit-Learn, XGBoost, SHAP
* **Visualization & Deployment:** Matplotlib, Seaborn, Streamlit

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/explainable-customer-churn-engine.git](https://github.com/YOUR_USERNAME/explainable-customer-churn-engine.git)
   cd explainable-customer-churn-engine
