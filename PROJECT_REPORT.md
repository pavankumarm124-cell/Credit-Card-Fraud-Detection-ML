# Fraud Detection Project Report

## Process overview
I selected 18 columns: Time, V1 to V15, Amount and Class. Class tells whether a transaction is normal or fraudulent. I checked for missing values, prepared the data and used Logistic Regression to predict the class. I used Matplotlib for graphs.

## Model selection
Logistic Regression is a simple starting model for two possible outcomes. Scaling helps it work with features on different scales. Balanced class weights give the rare fraud class more weight during training.

## Challenges
- Fraud is rare compared with normal transactions, so accuracy alone can be misleading.
- Missing values must be checked before training. The earlier check on the selected uploaded columns showed no missing values. The script checks again and removes incomplete rows if present.
- I considered extra feature engineering but chose to keep the original selected inputs for a simpler baseline.
- A previous Random Forest feature-ranking attempt was interrupted. This version uses the magnitude of standardized Logistic Regression coefficients for a simple model-based ranking.

## Evaluation and insights
The script calculates accuracy, precision, recall, F1 and ROC-AUC and plots a confusion matrix and ROC curve. Five-fold cross-validation on the training set checks consistency across splits. Precision measures how many flagged transactions are fraud; recall measures how many actual frauds are found. A confusion matrix shows correct and incorrect predictions.

Actual scores and feature rankings must be obtained by running the script. No unverified performance results are claimed here.

## Conclusion
This project provides a basic fraud detection workflow. Future work could compare other models and evaluate on later transactions.
