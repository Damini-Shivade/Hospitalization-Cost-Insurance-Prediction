# Hospitalization Cost & Insurance Charges Prediction

## Overview
This project uses Decision Tree Regression to predict individual medical insurance charges based on patient-related information using the Medical Cost Personal Dataset.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Google Colab

## Machine Learning Algorithm
- Decision Tree Regression

## Dataset Features
- Age
- Sex
- BMI
- Children
- Smoker
- Region

**Target Variable:** Charges

## Workflow
1. Data Loading and Inspection
2. Data Cleaning and Duplicate Removal
3. Categorical Feature Encoding
4. One-Hot Encoding
5. Train-Test Split
6. Decision Tree Regression
7. Model Evaluation using MAE, MSE, RMSE and R²
8. Overfitting Analysis

## Results
- MAE: 2700.57
- RMSE: 6011.43
- R² Score: 0.8033
- Training R²: 1.0000

The difference between training and testing performance indicates overfitting.

## Future Improvements
- Hyperparameter Tuning
- Linear Regression Comparison
- Random Forest Regression
- Model Optimization
