# Credit Card Fraud Detection Using Logistic Regression

A beginner-friendly machine learning project for identifying potentially fraudulent credit card transactions.

## Dataset
Download [Credit Card Fraud Detection on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place `creditcard.csv` inside `data/`. The dataset is not included in this repository. Check its terms before redistributing it.

We use 18 columns: Time, V1–V15, Amount and Class. Class is the target: 0 = normal, 1 = fraud. The other 17 columns are inputs. V1–V15 are anonymized features.

## Project structure
```
main.py
requirements.txt
README.md
.gitignore
data/README.md
```

## Run locally
Install Python 3.10 or later, then open a terminal in the project folder:
```
python -m pip install -r requirements.txt
python main.py
```
On Windows, use `py` instead of `python` if needed. Put the dataset in `data/creditcard.csv` first.

## Workflow
1. Select the 18 required columns and check missing values.
2. Remove rows with missing values and check the target labels.
3. Split into 80% training and 20% testing, keeping the class ratio.
4. Scale inputs within a pipeline and train class-weighted Logistic Regression.
5. Evaluate accuracy, precision, recall, F1 and ROC-AUC; create a confusion matrix and ROC curve.
6. Plot the largest absolute standardized model coefficients as a simple feature ranking.
7. Run stratified five-fold cross-validation on the training set.

No additional engineered features are used. Scaling is fitted only on training data within the pipeline. The coefficient ranking describes this model, not causal effects.

## Outputs
Running the script creates `results/` with metrics.csv, classification_report.txt, confusion_matrix.png, roc_curve.png, feature_coefficients.csv, feature_importance.png and cross_validation.csv. Results are not precomputed; run the script to generate your own values. The results folder is ignored by Git by default; remove that rule if you want to publish generated results.

## Limitations
Fraud is rare, so accuracy alone can be misleading. Review precision and recall together. This is an educational baseline, not a production fraud system. Random splitting does not test future-time performance.
