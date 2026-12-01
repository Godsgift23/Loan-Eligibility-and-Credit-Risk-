# Intelligent Loan Eligibility and Credit Risk Prediction System

A supervised machine learning application that evaluates loan applicant profiles to predict loan eligibility and estimate credit repayment risk. Built with **Python**, **Pandas**, **NumPy**, **Matplotlib**, **Seaborn**, **Scikit-learn**, and **Streamlit**.

---

## Project Overview

Financial institutions and lending platforms rely on accurate credit assessments to manage default risk while extending credit to qualified applicants. This project builds an end-to-end classification pipeline that:
- Cleans and explores historical loan application records.
- Engineers domain-specific financial ratios inside a leak-free Scikit-learn pipeline.
- Trains and benchmarks **Logistic Regression**, **Decision Tree**, and **Random Forest** classifiers.
- Exports the top-performing model along with evaluation metrics and visualizations.
- Serves real-time eligibility decisions and risk estimates through an interactive Streamlit web app.

---

## Repository Structure

```text
Loan-Eligibility-and-Credit-Risk/
├── data/
│   └── loan_data.csv              # Historical loan dataset
├── models/
│   └── best_loan_model.joblib     # Serialized best-performing Scikit-learn pipeline
├── reports/
│   ├── eda_plots.png              # Exploratory data analysis charts
│   ├── model_comparison.png       # Confusion matrices and model comparison visuals
│   └── evaluation_report.md       # Generated evaluation summary and classification report
├── src/
│   ├── feature_engineering.py     # Custom transformer (LoanFeatureEngineer)
│   └── train_evaluate.py          # Data cleaning, EDA, training, evaluation, export
├── app.py                         # Streamlit interactive web interface
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
