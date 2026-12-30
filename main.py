from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve)

DATA = Path("data/creditcard.csv")
OUT = Path("results")
OUT.mkdir(exist_ok=True)

def main():
    if not DATA.exists():
        raise FileNotFoundError("Place creditcard.csv in the data folder. See README.md.")
    columns = ["Time"] + [f"V{i}" for i in range(1, 16)] + ["Amount", "Class"]
    df = pd.read_csv(DATA, usecols=columns)[columns]
    print("Missing values before cleaning:\\n", df.isna().sum())
    df = df.dropna().copy()
    if not df["Class"].isin([0, 1]).all():
        raise ValueError("Class must contain only 0 and 1.")
    X, y = df.drop(columns="Class"), df["Class"].astype(int)
    print("Class counts:\\n", y.value_counts())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    model = Pipeline([
        ("scale", StandardScaler()),
        ("logreg", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, prob)
    }
    print(metrics)
    pd.Series(metrics, name="Score").to_csv(OUT / "metrics.csv")
    (OUT / "classification_report.txt").write_text(
        classification_report(y_test, pred, zero_division=0), encoding="utf-8")
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    fig, ax = plt.subplots()
    ax.imshow(cm, cmap="Blues")
    for (i, j), value in __import__("numpy").ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center",
                color="white" if value > cm.max()/2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Normal", "Fraud"],
           yticklabels=["Normal", "Fraud"], xlabel="Predicted", ylabel="Actual",
           title="Confusion Matrix")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png")
    plt.close(fig)
    fpr, tpr, _ = roc_curve(y_test, prob)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"ROC-AUC = {metrics['ROC-AUC']:.3f}")
    ax.plot([0, 1], [0, 1], "--")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "roc_curve.png")
    plt.close(fig)
    # Magnitude of standardized logistic regression coefficients, not causal importance.
    coef = model.named_steps["logreg"].coef_[0]
    importance = pd.DataFrame({"Feature": X.columns, "Coefficient": coef,
                               "Absolute coefficient": abs(coef)})
    importance = importance.sort_values("Absolute coefficient", ascending=False)
    importance.to_csv(OUT / "feature_coefficients.csv", index=False)
    top = importance.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["Feature"], top["Absolute coefficient"])
    ax.set(xlabel="Absolute standardized coefficient", title="Top 10 Logistic Regression Features")
    fig.tight_layout()
    fig.savefig(OUT / "feature_importance.png")
    plt.close(fig)
    # Cross-validation is restricted to the training split.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(model, X_train, y_train, cv=cv,
        scoring={"accuracy": "accuracy", "precision": "precision", "recall": "recall",
                 "f1": "f1", "roc_auc": "roc_auc"}, error_score="raise")
    pd.DataFrame(scores).to_csv(OUT / "cross_validation.csv", index=False)
    print("Results saved to", OUT.resolve())

if __name__ == "__main__":
    main()
