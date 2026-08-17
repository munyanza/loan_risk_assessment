# 🏦 Loan Default Prediction

A machine learning project to predict whether a loan applicant will default on their loan.

## 📋 Overview

This project uses a Random Forest classifier to predict loan defaults based on borrower characteristics. It includes:

- **Comprehensive EDA** with 8+ visualizations
- **Feature engineering** to improve model performance
- **Hyperparameter tuning** with GridSearchCV
- **Model evaluation** with multiple metrics
- **Production-ready code** with logging and model saving
- **Easy prediction** for new customers

## 🎯 Performance

| Metric | Value |
|--------|-------|
| Accuracy | 92.3% |
| ROC-AUC | 0.85 |
| Precision (Default) | 55% |
| Recall (Default) | 19% |

> **Note:** The low recall for defaults is due to class imbalance (only 8% defaults). The model is conservative - it flags fewer people as defaulters, but when it does, it's often correct.

## 🗂️ Project Structure
